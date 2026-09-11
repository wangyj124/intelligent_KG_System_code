"""
extract_entities.py —— 实体识别模块（ops 版）

与 maint/extract_entities.py 的区别：
    并发白名单扩展：ops 版本在 vllm 基础上还支持 openai_api 模式并发，
    remote_api（openai_api）调用时也可启用多线程并发，不强制降为串行。


职责：
    对每个文本块（chunk）调用 LLM 进行实体抽取（ops 版），并将结果增量写入本地文件；
    最终对所有 chunk 的实体去重合并，记录每个实体出现的 chunk_id 列表。

输入（extract_entities_incremental）：
    chunks      (list[dict]) : chunk_doc 生成的文本块列表，每项至少包含：
                               {"id": int, "chunk_name": str, "content": str}
    output_file (str)        : 增量输出的 JSONL 文件路径（每行一个 JSON 对象）
    max_workers (int)        : 并发线程数，非 vLLM 模式下强制降为 1

输出（extract_entities_incremental）：
    list[dict]，同时将结果追加写入 output_file（JSONL 格式），每项格式：
    {
        "chunk_id"   : str,        # 文本块 ID
        "chunk_name" : str,        # 文档名称
        "content"    : str,        # 文本块内容
        "entities"   : list[dict], # 有效实体列表（经过验证）
        "prompt"     : str,        # 本次调用的 Prompt（调试用）
        "entity"     : list[dict]  # 同 entities（冗余字段，保持向后兼容）
    }
    entities 列表中每项格式：
    {"entity_name": str, "entity_type": str}

输入（merge_entities）：
    entities_results (list[dict]) : extract_entities_incremental 的返回值
    output_file      (str)        : 合并结果输出路径（标准 JSON 数组文件）

输出（merge_entities）：
    写入 output_file，格式为 list[dict]，每项：
    {
        "entity_name" : str,       # 实体名称
        "entity_type" : str,       # 实体类型
        "chunk_ids"   : list[str], # 出现过该实体的所有 chunk_id
        "count"       : int        # 出现的 chunk 数量（即 chunk_ids 长度）
    }

断点续跑机制：
    extract_entities_incremental 启动时会读取 output_file 中已处理的 chunk_id，
    仅对未处理的 chunk 发起 LLM 调用，支持中断后重新运行。

并发说明：
    - vLLM 模式：支持多线程并发（max_workers 由配置或参数指定）
    - 非 vLLM 模式（local / ollama / remote_api）：强制串行（max_workers=1），
      防止显存竞争或 API 频率限制
"""

import json
import os
import re
import argparse
from typing import List, Dict, Set
from utils import save_json
from generate_prompt_relation import generate_entity_prompt_and_context
from llm_caller_relation import SETTINGS, call_llm
from parsers import parse_entities
from collections import Counter, defaultdict

import concurrent.futures
import threading

# 全局文件写锁：防止多线程并发写入同一 JSONL 文件时数据错乱
FILE_WRITE_LOCK = threading.Lock()


def is_entity_in_text(entity_name: str, text: str) -> bool:
    """
    校验实体名称是否真实出现在原文中（模糊匹配，忽略大小写和空格）。
    用于过滤 LLM 幻觉产生的、文本中不存在的实体。

    参数：
        entity_name (str) : 待验证的实体名称
        text        (str) : 原始文本块内容

    返回：
        bool : True 表示实体在文本中存在
    """
    e = entity_name.strip().lower()
    t = text.lower()
    # 允许实体名称中的空格在文本中对应零或多个空白字符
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


def _process_single_chunk(chunk: dict) -> dict:
    """
    工作函数：对单个 chunk 执行实体抽取，供线程池调用。

    处理步骤：
        1. 调用 generate_entity_prompt_and_context 生成 Prompt
        2. 调用 call_llm 获取 LLM 输出
        3. 调用 parse_entities 解析文本为结构化实体列表
        4. 校验每个实体是否真实存在于原文（过滤幻觉）
        5. 过滤重复实体（以 entity_name 为 key 去重）
        6. 过滤超长实体名（> 7 字符的视为抽取错误）

    参数：
        chunk (dict) : 单个文本块，包含 id / chunk_name / content 字段

    返回：
        dict，格式：
        {
            "status"   : "success" | "error",
            "chunk_id" : str,
            "data"     : dict  # 成功时包含实体结果
            "error_msg": str   # 失败时包含错误信息
        }
    """
    chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))
    chunk_name = chunk.get("chunk_name") or chunk.get("chunk_name", "未知文档")
    content = chunk.get("content", "")

    try:
        # Step A：生成 Prompt
        entity_prompt, entity_context = generate_entity_prompt_and_context(chunk_name, content)
        # Step B：调用 LLM
        entity_text = call_llm(entity_prompt, entity_context, mode="entity")
        # Step C：解析 LLM 输出
        entities = parse_entities(entity_text)

        # Step D/E/F：过滤不合规实体
        valid_entities = []
        seen_entities = set()
        for ent in entities:
            name = ent["entity_name"]
            if (name not in seen_entities              # 去重
                    and is_entity_in_text(name, content)  # 必须在原文中存在
                    and len(name) <= 7):               # 名称长度限制
                valid_entities.append(ent)
                seen_entities.add(name)

        result = {
            "chunk_id": chunk_id,
            "chunk_name": chunk_name,
            "content": content,
            "entities": valid_entities,
            "prompt": entity_prompt,
            "entity": valid_entities  # 冗余字段，保持向后兼容
        }
        return {"status": "success", "chunk_id": chunk_id, "data": result}
    except Exception as e:
        return {"status": "error", "chunk_id": chunk_id, "error_msg": str(e)}


def extract_entities_incremental(chunks: List[Dict], output_file: str, max_workers: int = 5) -> List[Dict]:
    """
    增量提取全部 chunk 的实体，支持多线程并发（vLLM 模式）和断点续跑。

    输入：
        chunks      (list[dict]) : process_single_document_flow 输出的 chunk 列表
        output_file (str)        : 增量结果的 JSONL 文件路径
                                   （每行一个 JSON 对象，程序中断后可续跑）
        max_workers (int)        : 最大并发线程数；非 vLLM 模式强制为 1

    输出：
        list[dict] : 所有已处理 chunk 的实体结果（含本次新增 + 历史已有）
        同时将新处理的结果追加写入 output_file

    并发保护：
        非 vLLM 模式（local/ollama/remote_api）下 max_workers 强制降为 1，
        避免显存竞争或 API 速率限制触发失败。
    """
    if max_workers is None:
        max_workers = SETTINGS.get("llm", {}).get("vllm", {}).get("max_workers", 5)

    # 非 vLLM 模式：强制串行，防止显存溢出或调度报错
    # ops 版本：vllm 和 openai_api 均支持并发，其余模式（local/ollama）强制串行
    er_type = SETTINGS.get("llm", {}).get("er_type", "local")
    if er_type not in ["vllm", "openai_api"]:
        if max_workers > 1:
            print(f" 检测到当前为 {er_type} 模式，为防止显存溢出或调度报错，已强制将并发数降级为1(串行处理)。")
        max_workers = 1

    # 读取已处理 chunk_id，实现断点续跑
    processed_chunk_ids = load_processed_chunk_ids(output_file)
    results = []

    # 若输出文件已存在，加载历史结果
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            results = [json.loads(line.strip()) for line in f]

    # 过滤出未处理的 chunk
    pending_chunks = []
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))
        if chunk_id not in processed_chunk_ids:
            pending_chunks.append(chunk)

    if not pending_chunks:
        return results

    print(f" 准备并发处理 {len(pending_chunks)} 个 chunk, 并发数: {max_workers}")

    # 线程池并发处理（串行时 max_workers=1，效果等同于串行）
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_chunk = {executor.submit(_process_single_chunk, chunk): chunk for chunk in pending_chunks}

        for future in concurrent.futures.as_completed(future_to_chunk):
            chunk = future_to_chunk[future]
            chunk_id = chunk.get("chunk_id") or chunk.get("id") or str(chunk.get("chunk_id", ""))

            res = future.result()
            if res["status"] == "success":
                data = res["data"]
                # 线程安全写入：使用全局锁保护文件追加操作
                with FILE_WRITE_LOCK:
                    with open(output_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(data, ensure_ascii=False) + "\n")
                        f.flush()
                results.append(data)
                print(f"完成 chunk_id: {chunk_id} | 提取有效实体数：{len(data['entities'])}")
            else:
                print(f"处理 chunk_id {chunk_id} 时出错: {res['error_msg']}")

    return results


def merge_entities(entities_results: List[Dict], output_file: str):
    """
    合并所有 chunk 的实体结果，去重并记录每个实体出现的 chunk_id 列表。

    输入：
        entities_results (list[dict]) : extract_entities_incremental 的返回值
        output_file      (str)        : 合并结果的输出 JSON 文件路径

    输出：
        写入 output_file，格式为 list[dict]，每项：
        {
            "entity_name" : str,       # 实体名称（去重后唯一）
            "entity_type" : str,       # 实体类型
            "chunk_ids"   : list[str], # 该实体出现的所有 chunk_id
            "count"       : int        # 出现的 chunk 数量
        }

    说明：
        同一实体名称在不同 chunk 中的类型以首次出现为准。
        chunk_ids 使用 set 去重后转为 list。
    """
    entity_map = {}

    for result in entities_results:
        chunk_id = result["chunk_id"]
        for entity in result["entities"]:
            entity_name = entity["entity_name"]
            entity_type = entity["entity_type"]

            if entity_name in entity_map:
                entity_map[entity_name]["chunk_ids"].add(chunk_id)
            else:
                entity_map[entity_name] = {
                    "entity_name": entity_name,
                    "entity_type": entity_type,
                    "chunk_ids": {chunk_id}
                }

    merged_entities = [
        {
            "entity_name": entity["entity_name"],
            "entity_type": entity["entity_type"],
            "chunk_ids": list(entity["chunk_ids"]),
            "count": len(entity["chunk_ids"])
        }
        for entity in entity_map.values()
    ]

    save_json(merged_entities, output_file)


def main():
    parser = argparse.ArgumentParser(description='实体识别和合并工具')
    parser.add_argument('--input', '-i', required=True, help='输入chunks JSON文件路径')
    parser.add_argument('--output-entities', '-oe', required=True, help='输出实体JSON文件路径')
    parser.add_argument('--output-merged', '-om', required=True, help='输出合并实体JSON文件路径')
    parser.add_argument('--skip-entity-extraction', action='store_true', help='跳过实体提取，只进行合并')
    parser.add_argument('--workers', type=int, default=5, help='并行处理的线程数')

    args = parser.parse_args()

    print(f"正在加载chunks数据: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"加载完成，共 {len(chunks)} 个chunks")

    if not args.skip_entity_extraction:
        print(f"开始实体提取，结果将保存到: {args.output_entities}")
        entities_results = extract_entities_incremental(chunks, args.output_entities, max_workers=args.workers)
        print(f"实体提取完成，共处理 {len(entities_results)} 个chunks")
    else:
        print("跳过实体提取，直接加载已有结果")
        if os.path.exists(args.output_entities):
            with open(args.output_entities, "r", encoding="utf-8") as f:
                entities_results = [json.loads(line.strip()) for line in f]
            print(f"加载已有实体结果: {len(entities_results)} 个chunks")
        else:
            print(f"错误: 实体结果文件不存在: {args.output_entities}")
            return

    print(f"开始实体合并，结果将保存到: {args.output_merged}")
    merge_entities(entities_results, args.output_merged)
    print("实体合并完成")

    with open(args.output_merged, "r", encoding="utf-8") as f:
        merged_entities = json.load(f)

    print(f"\n=== 统计信息 ===")
    print(f"总实体数量: {len(merged_entities)}")


if __name__ == "__main__":
    main()
