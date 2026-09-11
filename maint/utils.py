"""
utils.py —— 通用工具函数模块

职责：
    提供 JSON 和 CSV 文件的统一读写接口，供 pipeline 各步骤调用。

对外接口：
    save_json(json_content, output_path)
        输入：任意可序列化的 Python 对象，目标文件路径（字符串）
        输出：在 output_path 处写入格式化的 UTF-8 JSON 文件，无返回值

    save_relations_to_csv(relations, path)
        输入：关系字典列表，每项包含 entity1 / entity1_type / relation /
              entity2 / entity2_type / chunk_id
        输出：写入带 BOM 的 UTF-8 CSV 文件（表头：实体1, 实体1类型, 关系动词,
              实体2, 实体2类型, chunk_id），无返回值

    save_relations_to_csv_second(relations, path)
        输入：关系字典列表，每项包含 entity1 / relation_type / verb /
              entity2 / chunk_id（由 parsers.parse_relations_second 生成）
        输出：写入带 BOM 的 UTF-8 CSV 文件（表头：head_entity, relation,
              tail_entity, chunk_id），关系字段格式为 "关系类型(具体动词)"，
              无返回值

    read_json_any(path) -> Any
        输入：JSON 文件路径
        输出：反序列化后的 Python 对象

    save_json_any(data, path)
        输入：任意可序列化的 Python 对象，目标文件路径
        输出：写入格式化的 UTF-8 JSON 文件，无返回值
"""

import os
import json
from typing import Any


def save_json(json_content, output_path):
    """
    将 Python 对象序列化并保存为 JSON 文件。
    若目标目录不存在则自动创建。

    参数：
        json_content : 任意可 JSON 序列化的对象（list / dict 等）
        output_path  : 输出文件完整路径（字符串）
    """
    # 若父目录不存在则递归创建，防止写入时报路径不存在的错误
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(output_path, 'w', encoding='utf-8') as f:
        # ensure_ascii=False 保留中文，indent=4 增强可读性
        json.dump(json_content, f, ensure_ascii=False, indent=4)


def save_relations_to_csv(relations, path: str):
    """
    将关系列表（旧版三元组格式）保存为 CSV 文件。
    表头：实体1, 实体1类型, 关系动词, 实体2, 实体2类型, chunk_id

    参数：
        relations : list[dict]，每个 dict 应包含以下字段：
                    - entity1        (str)  头实体名称
                    - entity1_type   (str)  头实体类型（可缺省，缺省写空字符串）
                    - relation       (str)  关系动词
                    - entity2        (str)  尾实体名称
                    - entity2_type   (str)  尾实体类型（可缺省，缺省写空字符串）
                    - chunk_id       (int/str)  来源文本块 ID
        path      : 输出 CSV 文件路径
    """
    import csv
    # utf-8-sig 写入 BOM，确保 Excel 打开中文不乱码
    with open(path, "w", encoding="utf-8-sig", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["实体1", "实体1类型", "关系动词", "实体2", "实体2类型", "chunk_id"])
        for r in relations:
            writer.writerow([
                r["entity1"],
                r.get("entity1_type", ""),   # 若无类型字段则写空字符串
                r["relation"],
                r["entity2"],
                r.get("entity2_type", ""),
                r["chunk_id"]
            ])


def save_relations_to_csv_second(relations, path: str):
    """
    将关系列表（新版四元组格式）保存为 CSV 文件。
    表头：head_entity, relation, tail_entity, chunk_id
    relation 列格式为 "关系类型(具体动词)"，例如：发生(出现)

    参数：
        relations : list[dict]，每个 dict 应包含以下字段：
                    - entity1        (str)  头实体名称
                    - relation_type  (str)  关系类型（如 "发生"）
                    - verb           (str)  具体动词（如 "出现"）
                    - entity2        (str)  尾实体名称
                    - chunk_id       (int/str)  来源文本块 ID
        path      : 输出 CSV 文件路径
    """
    import csv
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['head_entity', 'relation', 'tail_entity', 'chunk_id'])

        for rel in relations:
            # 将关系类型和具体动词合并为 "类型(动词)" 的复合字符串，便于 Neo4j 解析
            relation = f"{rel['relation_type']}({rel['verb']})"
            writer.writerow([
                rel['entity1'],
                relation,
                rel['entity2'],
                rel['chunk_id']
            ])


def read_json_any(path: str):
    """
    读取 JSON 文件并反序列化。

    参数：
        path : JSON 文件路径
    返回：
        反序列化后的 Python 对象（list / dict 等）
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_any(data: Any, path: str):
    """
    将任意 Python 对象序列化并保存为格式化 JSON 文件。

    参数：
        data : 任意可 JSON 序列化的 Python 对象
        path : 输出文件路径
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
