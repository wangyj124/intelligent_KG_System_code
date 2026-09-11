"""
extract_relations.py —— 关系抽取模块（ops 版）

与 maint/extract_relations.py 的区别：
    并发白名单扩展：ops 版本在 vllm 基础上还支持 openai_api 模式并发。


职责：
    基于实体识别结果，对每个文本块调用 LLM 进行关系抽取，
    将实体对之间的语义关系提取为结构化三元组（头实体, 关系, 尾实体）。

输入（extract_relations_incremental）：
    chunks           (list[dict]) : chunk_doc 生成的文本块列表
    entities_results (list[dict]) : extract_entities_incremental 的输出，
                                    每项需包含 chunk_id 和 entities 字段
    output_file      (str)        : 增量输出的 JSONL 文件路径
    max_workers      (int)        : 并发线程数，非 vLLM 模式强制降为 1

输出（extract_relations_incremental）：
    list[dict]，同时将新结果追加写入 output_file（JSONL 格式），每项格式：
    {
        "chunk_id"  : str,        # 文本块 ID
        "relations" : list[dict], # 有效关系列表（仅包含实体列表中存在的实体对）
        "prompt"    : str,        # 本次调用的 Prompt（调试用）
        "entity"    : list[dict], # 本 chunk 的实体列表
        "relation"  : list[dict]  # 同 relations（冗余字段，保持向后兼容）
    }
    relations 列表中每项格式：
    {
        "entity1"       : str,  # 头实体名称
        "relation_type" : str,  # 关系类型（12种预定义之一）
        "verb"          : str,  # 原文中的具体动词
        "entity2"       : str,  # 尾实体名称
        "entity1_type"  : str,  # 头实体类型
        "entity2_type"  : str   # 尾实体类型
    }

预定义关系类型（共 12 种，来自 generate_prompt_relation.py）：
    包括 / 发生 / 引起 / 表现为 / 采取 / 关联于 /
    应用于 / 使用 / 执行 / 用于诊断 / 反映 / 先于

关系有效性校验：
    头实体和尾实体必须均在本 chunk 的实体列表中存在，否则丢弃该关系，
    防止跨 chunk 实体对造成图谱噪音。

断点续跑机制：
    同 extract_entities_incremental，基于 chunk_id 实现增量续跑。

并发说明：
    同 extract_entities_incremental，非 vLLM 模式下强制串行。
"""

import json
import os
import re
import argparse
from typing import List, Dict, Set
from utils import save_relations_to_csv_second
from generate_prompt_relation import generate_relation_prompt_and_context_second
from llm_caller_relation import SETTINGS, call_llm
from parsers import parse_relations_second
from collections import Counter, defaultdict

import concurrent.futures
import threading

# 全局文件写锁：防止多线程并发写入同一 JSONL 文件时数据错乱
FILE_WRITE_LOCK = threading.Lock()


def is_entity_in_text(entity_name: str, text: str) -> bool:
    """
    校验实体名称是否真实出现在原文中（同 extract_entities 中的同名函数）。

    参数：
        entity_name (str) : 待验证的实体名称
        text        (str) : 原始文本块内容

    返回：
        bool : True 表示实体在文本中存在
    """
    e = entity_name.strip().lower()
    t = text.lower()
    pattern = re.escape(e).replace(r'\ ', r'\s*')
    return re.search(pattern, t) is not None


def load_processed_chunk_ids(output_file: str) -> Set[str]:
    """
    读取已处理的 chunk_id 集合，用于断点续跑时跳过已完成的块。

    参数：
        output_file (str) : 增量 JSONL 输出文件路径

    返回：
        set[str] : 已处理的 chunk_id 集合；文件不存在时返回空集合
    """
    if not os.path.exists(output_file):
        return set()

    with open(output_file, "r", encoding="utf-8") as f:
        data = [json.loads(line.strip()) for line in f]
    return {item["chunk_id"] for item in data}


def _process_single_relation_chunk(chunk: dict, entities: list) -> dict:
    """
    工作函数：对单个 chunk 执行关系抽取，供线程池调用。

    处理步骤：
        1. 若本 chunk 无关联实体则直接返回空关系列表
        2. 调用 generate_relation_prompt_and_context_second 生成 Prompt
        3. 调用 call_llm 获取 LLM 输出
        4. 调用 parse_relations_second 解析为结构化关系列表
        5. 校验关系两端实体均在本 chunk 实体列表中（实体合法性验证）
        6. 补全头尾实体的类型字段（entity1_type / entity2_type）

    参数：
        chunk    (dict) : 单个文本块（含 id / chunk_name / content）
        entities (list) : 本 chunk 对应的实体列表，格式：
                          [{"entity_name": str, "entity_type": str}, ...]

    返回：
        dict，格式：
        {
            "status"   : "success" | "error",
            "chunk_id" : str,
            "data"     : dict  # 成功时包含关系结果
            "error_msg": str   # 失败时包含错误信息
        }
    """
    chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))
    chunk_name = chunk.get("chunk_name") or chunk.get("chunk_name", "未知文档")
    content = chunk.get("content", "")

    try:
        relations = []
        valid_relations = []
        relation_prompt = ""

        if entities:
            # Step A：生成关系抽取 Prompt（携带本 chunk 的实体列表）
            relation_prompt, relation_context = generate_relation_prompt_and_context_second(
                chunk_name, content, entities
            )
            # Step B：调用 LLM
            relation_text = call_llm(relation_prompt, relation_context, mode="relation")
            # Step C：解析 LLM 输出
            relations = parse_relations_second(relation_text)

            # Step D/E：校验关系实体合法性并补全类型
            entity_names = {ent["entity_name"] for ent in entities}
            entity_type_map = {ent["entity_name"]: ent["entity_type"] for ent in entities}
            for rel in relations:
                # 关系两端实体均须在本 chunk 的实体列表中，否则丢弃
                if rel["entity1"] in entity_names and rel["entity2"] in entity_names:
                    rel["entity1_type"] = entity_type_map.get(rel["entity1"], "")
                    rel["entity2_type"] = entity_type_map.get(rel["entity2"], "")
                    valid_relations.append(rel)

        result = {
            "chunk_id": chunk_id,
            "relations": valid_relations,
            "prompt": relation_prompt,
            "entity": entities,
            "relation": valid_relations  # 冗余字段，保持向后兼容
        }
        return {"status": "success", "chunk_id": chunk_id, "data": result}
    except Exception as e:
        return {"status": "error", "chunk_id": chunk_id, "error_msg": str(e)}


def extract_relations_incremental(chunks: List[Dict], entities_results: List[Dict], output_file: str, max_workers: int = 5) -> List[Dict]:
    """
    增量提取全部 chunk 的关系，支持多线程并发（vLLM 模式）和断点续跑。

    输入：
        chunks           (list[dict]) : process_single_document_flow 输出的 chunk 列表
        entities_results (list[dict]) : extract_entities_incremental 的返回值，
                                        用于构建 chunk_id → entities 的映射
        output_file      (str)        : 增量结果的 JSONL 文件路径
        max_workers      (int)        : 最大并发线程数

    输出：
        list[dict] : 所有已处理 chunk 的关系结果（含本次新增 + 历史已有）
        同时将新处理的结果追加写入 output_file（JSONL 格式）

    并发保护：
        非 vLLM 模式下强制 max_workers=1，避免显存竞争。
    """
    if max_workers is None:
        max_workers = SETTINGS.get("llm", {}).get("vllm", {}).get("max_workers", 5)

    # 非 vLLM 模式：强制串行
    # ops 版本：vllm 和 openai_api 均支持并发，其余模式（local/ollama）强制串行
    er_type = SETTINGS.get("llm", {}).get("er_type", "local")
    if er_type not in ["vllm", "openai_api"]:
        if max_workers > 1:
            print(f" 检测到当前为 {er_type} 模式，为防止显存溢出或调度报错，已强制将关系抽取并发数降级为1(串行处理)。")
        max_workers = 1

    # 读取已处理 chunk_id，实现断点续跑
    processed_chunk_ids = load_processed_chunk_ids(output_file)
    results = []

    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            results = [json.loads(line.strip()) for line in f]

    # 构建 chunk_id → entities 映射，供关系抽取时定向查找本 chunk 实体列表
    chunk_entities_map = {res["chunk_id"]: res["entities"] for res in entities_results}

    # 过滤出未处理的 chunk
    pending_chunks = []
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))
        if chunk_id and chunk_id not in processed_chunk_ids:
            pending_chunks.append(chunk)

    if not pending_chunks:
        return results

    print(f"准备并发处理 {len(pending_chunks)} 个 chunk 的关系, 并发数: {max_workers}")

    # 线程池并发处理
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_chunk = {}
        for chunk in pending_chunks:
            chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))
            # 从映射中获取本 chunk 对应的实体列表，无则传空列表
            ents = chunk_entities_map.get(chunk_id, [])
            future = executor.submit(_process_single_relation_chunk, chunk, ents)
            future_to_chunk[future] = chunk

        for future in concurrent.futures.as_completed(future_to_chunk):
            chunk = future_to_chunk[future]
            chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))

            res = future.result()
            if res["status"] == "success":
                data = res["data"]
                # 线程安全写入
                with FILE_WRITE_LOCK:
                    with open(output_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(data, ensure_ascii=False) + "\n")
                        f.flush()
                results.append(data)
                print(f"完成关系 chunk_id: {chunk_id} | 提取有效关系数：{len(data['relations'])}")
            else:
                print(f"处理关系 chunk_id {chunk_id} 时出错: {res['error_msg']}")

    return results


def main():
    parser = argparse.ArgumentParser(description='实体关系提取工具')
    parser.add_argument('--input-chunks', '-ic', required=True, help='输入chunks JSON文件路径')
    parser.add_argument('--input-entities', '-ie', required=True, help='输入实体JSON文件路径')
    parser.add_argument('--output-relations', '-or', required=True, help='输出关系JSON文件路径')
    parser.add_argument('--output-csv', '-oc', required=True, help='输出CSV文件路径')
    parser.add_argument('--skip-relation-extraction', action='store_true', help='跳过关系提取，只进行CSV转换')
    parser.add_argument('--workers', type=int, default=5, help='并行处理的线程数')

    args = parser.parse_args()

    print(f"正在加载chunks数据: {args.input_chunks}")
    with open(args.input_chunks, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"加载完成，共 {len(chunks)} 个chunks")

    print(f"正在加载实体数据: {args.input_entities}")
    with open(args.input_entities, "r", encoding="utf-8") as f:
        entities_results = [json.loads(line.strip()) for line in f]
    print(f"加载完成，共 {len(entities_results)} 个实体结果")

    if not args.skip_relation_extraction:
        print(f"开始关系提取，结果将保存到: {args.output_relations}")
        relations_results = extract_relations_incremental(
            chunks, entities_results, args.output_relations, max_workers=args.workers
        )
        print(f"关系提取完成，共处理 {len(relations_results)} 个chunks")
    else:
        print("跳过关系提取，直接加载已有结果")
        if os.path.exists(args.output_relations):
            with open(args.output_relations, "r", encoding="utf-8") as f:
                relations_results = [json.loads(line.strip()) for line in f]
            print(f"加载已有关系结果: {len(relations_results)} 个chunks")
        else:
            print(f"错误: 关系结果文件不存在: {args.output_relations}")
            return

    print(f"开始转换为CSV，结果将保存到: {args.output_csv}")
    all_relations = []
    for result in relations_results:
        for rel in result["relations"]:
            rel["chunk_id"] = result["chunk_id"]
            all_relations.append(rel)

    save_relations_to_csv_second(all_relations, args.output_csv)
    print(f"CSV转换完成，共 {len(all_relations)} 个关系")

    print(f"\n=== 统计信息 ===")
    print(f"总关系数量: {len(all_relations)}")


if __name__ == "__main__":
    main()
