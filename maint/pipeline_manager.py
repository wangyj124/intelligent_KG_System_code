"""
pipeline_manager.py —— 知识图谱构建全流程调度模块

职责：
    串联 8 个子步骤，完成从原始文档到 Neo4j 图谱 + Elasticsearch 向量索引的全流程自动化处理。
    支持两种调用方式：
        - 函数调用模式：由 api_server.py 调用 run_pipeline_flow()，携带任务 ID 和状态回调
        - 命令行模式：直接运行脚本，适合本地调试

输入（run_pipeline_flow）：
    input_path_str  (str)      : 原始文档路径，支持 .docx / .xlsx / .xls / .md / .txt
    output_dir_str  (str)      : 中间文件和结果的输出根目录
    task_id         (str)      : 任务唯一标识（用于 ES 任务状态更新）
    update_fn       (callable) : 状态回调函数，签名为 (task_id: str, data: dict) -> None
                                 在每个步骤开始/结束时调用，将日志同步写入 ES
    chunk_size      (int)      : 文本切块大小（字符数），默认 500

输出：
    中间文件（output_dir 下，以文档 UUID 为命名前缀）：
        chunks_<uuid>.json          : Step 1 输出，文本块列表
        entities_raw_<uuid>.json    : Step 2 输出，实体识别原始结果（JSONL）
        entities_merged_<uuid>.json : Step 2 输出，合并去重后的实体列表
        entities_<uuid>.csv         : Step 3 输出，过滤后的实体 CSV
        entities_with_system_<uuid>.csv : Step 5 输出，含系统属性标注的实体 CSV
        relations_<uuid>.json       : Step 4 输出，关系抽取原始结果（JSONL）
        relations_<uuid>.csv        : Step 4 输出，关系 CSV
        vectors_<uuid>/             : Step 7 输出目录，含向量矩阵和元数据

    图数据库（Neo4j）：
        :实体 节点（Step 6 写入，MERGE 增量）
        :RELATION 关系边（Step 6 写入，MERGE 增量）
        :System 节点及 BELONGS_TO_SYSTEM 关系（Step 6 自动关联）

    向量检索索引（Elasticsearch）：
        ES 索引（Step 8 写入，全局唯一 ID 保证幂等）

Pipeline 步骤索引：
    Step 1: chunk_doc           —— 文档读取与文本切块
    Step 2: extract_entities    —— LLM 实体识别
    Step 3: entities_json_to_csv —— 实体过滤与 CSV 导出
    Step 4: extract_relations   —— LLM 关系抽取
    Step 5: system_nodes_add    —— 系统功能维度标注
    Step 6: import_neo4j        —— Neo4j 图数据库导入
    Step 7: generate_vectors    —— 文本向量化
    Step 8: import_es           —— Elasticsearch 向量索引导入
"""

import os
import argparse
import re
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

# 导入各子模块
import chunk_doc
import extract_entities
import entities_json_to_csv
import extract_relations
import system_nodes_add
import neo4j_manage_entity
import neo4j_manage_relation
import step1_generate_vectors
import step2_import_es

# ================= 辅助日志工具 =================

def get_now():
    """返回当前时间字符串，格式：YYYY-MM-DD HH:MM:SS"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


@contextmanager
def log_step(step_name, task_id, update_fn):
    """
    步骤日志上下文管理器：在步骤开始和结束时分别打印日志并回调状态更新函数。

    使用方式：
        with log_step("chunk_doc", task_id, update_fn):
            # 执行步骤逻辑
            ...

    参数：
        step_name  (str)      : 步骤名称（用于日志显示）
        task_id    (str)      : 任务唯一标识（传递给 update_fn）
        update_fn  (callable) : 状态回调函数，签名为 (task_id: str, data: dict) -> None
                                data 格式：{"current_step_log": str}

    行为：
        - 进入 with 块时：打印开始日志并调用 update_fn
        - 退出 with 块时：计算耗时，打印结束日志并调用 update_fn
    """
    start_time = time.time()
    start_log = f"[{get_now()}] {step_name}: Start to process."

    print(start_log)
    update_fn(task_id, {"current_step_log": start_log})

    yield

    duration = time.time() - start_time
    end_log = f"[{get_now()}] {step_name}: Done ({duration:.2f}s)"

    print(end_log)
    update_fn(task_id, {"current_step_log": end_log})


# ================= 核心流水线 =================

def run_pipeline_flow(input_path_str, output_dir_str, task_id, update_fn, chunk_size=500):
    """
    知识图谱构建全流程入口函数。串联 8 个子步骤，从原始文档到图谱+向量索引。

    输入：
        input_path_str (str)      : 原始文档路径（.docx / .xlsx / .xls / .md / .txt）
        output_dir_str (str)      : 中间文件输出根目录（不存在则自动创建）
        task_id        (str)      : 任务唯一标识，写入 ES 任务状态记录
        update_fn      (callable) : 状态回调函数，用于将步骤日志同步到 ES
                                    签名：(task_id: str, data: dict) -> None
        chunk_size     (int)      : 文本切块大小（字符数），默认 500

    流程说明：
        文件路径中的 stem（不含扩展名）作为中间文件的命名前缀（UUID 标识），
        保证同一 pipeline 实例的中间文件相互隔离，支持多文档并发处理。

    异常处理：
        各步骤内部捕获自身异常，关键节点（如文档为空、ES 无法连接）会
        调用 update_fn 写入错误日志并 return 提前终止流程。
    """

    total_start = time.time()

    # ── 路径解析 ──────────────────────────────────────────────────
    input_path = Path(input_path_str)
    if not input_path.exists():
        raise FileNotFoundError(f"文件不存在: {input_path}")

    # 保留原始文件名（含扩展名），用于 Neo4j/ES 的 source_file 字段
    original_full_name = input_path.name
    # 以文件 stem（不含扩展名，通常为 UUID）作为中间文件命名前缀
    clean_name = input_path.stem
    print(f"使用原始 UUID 作为标识: {clean_name}")

    output_dir = Path(output_dir_str)
    output_dir.mkdir(exist_ok=True, parents=True)

    # ── 中间文件路径定义 ──────────────────────────────────────────
    # 所有中间文件以 clean_name 为后缀，相互隔离
    f_chunks        = output_dir / f"chunks_{clean_name}.json"          # Step 1 输出
    f_ent_raw       = output_dir / f"entities_raw_{clean_name}.json"    # Step 2 输出（JSONL）
    f_ent_merged    = output_dir / f"entities_merged_{clean_name}.json" # Step 2 输出（合并）
    f_ent_csv       = output_dir / f"entities_{clean_name}.csv"         # Step 3 输出
    f_ent_system_csv = output_dir / f"entities_with_system_{clean_name}.csv"  # Step 5 输出
    f_rel_json      = output_dir / f"relations_{clean_name}.json"       # Step 4 输出（JSONL）
    f_rel_csv       = output_dir / f"relations_{clean_name}.csv"        # Step 4 输出（CSV）
    vector_dir      = output_dir / f"vectors_{clean_name}"              # Step 7 输出目录
    vector_dir.mkdir(exist_ok=True, parents=True)

    print(f"开始全流程自动化处理...")

    # ════════════════════════════════════════════════════════════════
    # Step 1: 文本切块
    # ════════════════════════════════════════════════════════════════
    # 输入：原始文档文件（input_path）
    # 输出：f_chunks（JSON 文件，list[dict]，每项为一个文本块）
    #       文本块字段：id, chunk_name, content, chapter, section, subsection,
    #                   section_path, source_file
    # ────────────────────────────────────────────────────────────────
    with log_step("chunk_doc", task_id, update_fn):
        chunks = chunk_doc.process_single_document_flow(str(input_path), int(chunk_size))
        if chunks:
            chunk_doc.save_json(chunks, str(f_chunks))
        else:
            # 文档内容为空，终止 pipeline
            err_msg = f"[{get_now()}] Error: Chunks is empty."
            print(err_msg)
            update_fn(task_id, {"current_step_log": err_msg})
            return

    # ════════════════════════════════════════════════════════════════
    # Step 2: 实体识别
    # ════════════════════════════════════════════════════════════════
    # 输入：chunks（Step 1 输出的内存列表）
    # 输出：f_ent_raw（JSONL 文件，每行一个 chunk 的实体识别结果）
    #       f_ent_merged（JSON 文件，list[dict]，去重合并后的实体列表）
    #       字段：entity_name, entity_type, chunk_ids, count
    # ────────────────────────────────────────────────────────────────
    with log_step("extract_entities", task_id, update_fn):
        entities_results = extract_entities.extract_entities_incremental(chunks, str(f_ent_raw))
        extract_entities.merge_entities(entities_results, str(f_ent_merged))

    # ════════════════════════════════════════════════════════════════
    # Step 3: 实体转 CSV
    # ════════════════════════════════════════════════════════════════
    # 输入：f_ent_merged（Step 2 输出的合并实体 JSON）
    # 输出：f_ent_csv（CSV 文件，表头：实体名称, 实体类型, chunk_ids）
    #       仅保留 allowed_entity_types 白名单中的 11 种实体类型
    # ────────────────────────────────────────────────────────────────
    with log_step("entities_json_to_csv", task_id, update_fn):
        entities_json_to_csv.filter_entities_to_csv(str(f_ent_merged), str(f_ent_csv))

    # ════════════════════════════════════════════════════════════════
    # Step 4: 关系抽取
    # ════════════════════════════════════════════════════════════════
    # 输入：chunks（Step 1 内存列表）
    #       f_ent_raw（Step 2 输出的 JSONL，用于构建 chunk_id → entities 映射）
    # 输出：f_rel_json（JSONL 文件，每行一个 chunk 的关系抽取结果）
    #       f_rel_csv（CSV 文件，表头：head_entity, relation, tail_entity, chunk_id）
    #       relation 格式为 "关系类型(具体动词)"，如 "发生(出现)"
    # ────────────────────────────────────────────────────────────────
    with log_step("extract_relations", task_id, update_fn):
        # 从 JSONL 文件重新加载实体结果（保证与磁盘状态一致）
        with open(str(f_ent_raw), "r", encoding="utf-8") as f:
            entities_results_loaded = [json.loads(line.strip()) for line in f]

        relations_results = extract_relations.extract_relations_incremental(
            chunks, entities_results_loaded, str(f_rel_json)
        )

        # 将所有 chunk 的关系列表展开为扁平列表，补充 chunk_id 字段后保存 CSV
        all_relations = []
        for result in relations_results:
            for rel in result["relations"]:
                rel["chunk_id"] = result["chunk_id"]
                all_relations.append(rel)
        extract_relations.save_relations_to_csv_second(all_relations, str(f_rel_csv))

    # ════════════════════════════════════════════════════════════════
    # Step 5: 实体系统属性补全
    # ════════════════════════════════════════════════════════════════
    # 输入：f_ent_csv（Step 3 输出的实体 CSV，表头：实体名称, 实体类型, chunk_ids）
    # 输出：f_ent_system_csv（CSV，表头：实体名称, 实体类型, 系统属性, chunk_ids）
    #       "系统属性"为「人机料法环」五维度之一，或 "其他"
    # ────────────────────────────────────────────────────────────────
    with log_step("system_nodes_add", task_id, update_fn):
        system_nodes_add.run_system_category_labeling(str(f_ent_csv), str(f_ent_system_csv))

    # ════════════════════════════════════════════════════════════════
    # Step 6: 导入 Neo4j
    # ════════════════════════════════════════════════════════════════
    # 输入：f_ent_system_csv（Step 5 输出，含系统属性的实体 CSV）
    #       f_rel_csv（Step 4 输出的关系 CSV）
    # 输出：Neo4j 图数据库
    #       - 实体节点（:实体，MERGE 增量 Upsert）
    #       - System 节点及 BELONGS_TO_SYSTEM 关系
    #       - 关系边（:RELATION，MERGE 增量 Upsert）
    # ────────────────────────────────────────────────────────────────
    with log_step("import_neo4j", task_id, update_fn):
        # 导入实体节点
        entity_importer = neo4j_manage_entity.BatchNodeImporter(
            neo4j_manage_entity.URI,
            neo4j_manage_entity.USERNAME,
            neo4j_manage_entity.PASSWORD
        )
        try:
            entity_importer.import_nodes_from_csv(
                [str(f_ent_system_csv)],
                source_file=original_full_name  # 原始文件名写入 source_files 字段
            )
        finally:
            entity_importer.close()  # 确保连接释放

        # 导入关系边
        rel_importer = neo4j_manage_relation.RelationshipImporter(
            neo4j_manage_relation.URI,
            neo4j_manage_relation.USERNAME,
            neo4j_manage_relation.PASSWORD
        )
        try:
            rel_importer.import_relationships_from_csv(
                [str(f_rel_csv)],
                source_file=original_full_name
            )
        finally:
            rel_importer.close()

    # ════════════════════════════════════════════════════════════════
    # Step 7: 生成向量
    # ════════════════════════════════════════════════════════════════
    # 输入：f_chunks（Step 1 输出的 chunks JSON）
    # 输出：vector_dir/chunks_embeddings.npy（float32 向量矩阵，shape=(N, dim)）
    #       vector_dir/chunks_metadata.json（与向量严格对应的元数据）
    # ────────────────────────────────────────────────────────────────
    with log_step("generate_vectors", task_id, update_fn):
        step1_generate_vectors.process_and_save(
            str(f_chunks),
            str(vector_dir),
            source_file=original_full_name  # 统一来源标识，覆盖 chunk 中的 source_file
        )

    # ════════════════════════════════════════════════════════════════
    # Step 8: 导入 Elasticsearch
    # ════════════════════════════════════════════════════════════════
    # 输入：vector_dir（Step 7 的输出目录）
    # 输出：ES 索引，每条文档含语义向量和文本元数据
    #       文档字段：global_id, chunk_id, text, source_files, section_path, embedding
    # ────────────────────────────────────────────────────────────────
    with log_step("import_es", task_id, update_fn):
        if step2_import_es.es.ping():
            step2_import_es.import_data(str(vector_dir))
        else:
            # ES 无法连接时记录错误并继续（不终止流程，图谱已写入）
            err_msg = f"[{get_now()}] Error: Cannot connect to ES."
            print(err_msg)
            update_fn(task_id, {"current_step_log": err_msg})

    total_duration = time.time() - total_start
    final_log = f"[{get_now()}] Task done ({total_duration:.2f}s)"
    print(final_log)
    update_fn(task_id, {"current_step_log": final_log})


def main():
    """
    命令行入口：适合本地调试，提供 dummy 回调函数（不写入 ES 任务状态）。
    """
    parser = argparse.ArgumentParser(description="文档知识入库全流程自动化脚本")
    parser.add_argument("--input", "-i", required=True, help="原始输入文档路径")
    parser.add_argument("--output-dir", "-o", default="out", help="结果输出根目录")
    parser.add_argument("--chunk-size", default="500", help="切块大小（字符数）")

    args = parser.parse_args()

    # 命令行模式下，状态回调为空操作（不写 ES）
    def dummy_update(tid, data):
        pass

    try:
        run_pipeline_flow(args.input, args.output_dir, "cli_task", dummy_update, args.chunk_size)
    except Exception as e:
        print(f"{get_now()} Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
