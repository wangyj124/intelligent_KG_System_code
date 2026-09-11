"""
entities_json_to_csv.py —— 实体类型过滤与 CSV 导出模块（ops 版）

职责：
    从合并后的实体 JSON 文件中，过滤出符合运营域 Schema 的实体类型，
    并将结果导出为 CSV 文件，供后续 Neo4j 导入使用。

与 maint/entities_json_to_csv.py 的区别：
    maint 版本：「人机料法环」五维度，11 种类型，对应检修领域 Schema。
    ops  版本：运营域 Schema，11 种类型，侧重设备层级、运营数据和故障运营分析。

输入（filter_entities_to_csv）：
    input_file  (str) : merge_entities 生成的实体 JSON 文件路径
                        格式：list[dict]，每项包含：
                        {
                            "entity_name" : str,
                            "entity_type" : str,
                            "chunk_ids"   : list[str] | str,
                            "count"       : int
                        }
    output_file (str) : 输出 CSV 文件路径

输出（filter_entities_to_csv）：
    UTF-8 with BOM 的 CSV 文件，表头：实体名称, 实体类型, chunk_ids
    chunk_ids 列为逗号分隔的 ID 字符串，如 "0,3,7"
    仅保留 allowed_entity_types 中定义的 11 种运营域实体类型。

二次开发提示：
    - 修改实体类型集合：直接编辑 allowed_entity_types
    - 当前运营域实体类型与 generate_prompt_relation.py 中的定义须保持一致
"""

import json
import csv
import argparse
from typing import List, Dict, Set, Any

# ══════════════════════════════════════════════════════════════════
# 运营域实体类型白名单（11 种，对应 ops 领域 Schema）
#
# 与 maint 域的对照：
#   ops "子系统"     ≈ maint "子系统"
#   ops "核心部件"   ≈ maint "部件"（更细化为核心/子部件两级）
#   ops "子部件"     —— maint 无对应（ops 新增）
#   ops "传感器"     ≈ maint "操作工具"的一部分（独立成类）
#   ops "运行参数"   ≈ maint "运行数据"
#   ops "实时时序数据" —— maint 无对应（ops 新增）
#   ops "故障模式"   = maint "故障模式"
#   ops "故障现象"   ≈ maint "故障症状"
#   ops "故障归因"   ≈ maint "故障原因"
#   ops "处理措施"   ≈ maint "检修措施"
#   ops "维护预案"   —— maint 无对应（ops 新增）
#
# 二次开发：新增实体类型时，同步修改 generate_prompt_relation.py 中的定义。
# ══════════════════════════════════════════════════════════════════
allowed_entity_types = {
    "子系统",        # 设备功能子模块，如 燃料供给子系统
    "核心部件",      # 可独立拆装的关键物理单元，如 燃料喷嘴
    "子部件",        # 核心部件的下级组成单元，如 喷嘴密封圈
    "传感器",        # 监测设备状态的测量元件，如 热电偶、压力传感器
    "运行参数",      # 描述设备稳态运行的量化指标，如 额定功率、设计转速
    "实时时序数据",  # 运行中动态采集的时间序列数据，如 实时排温、振动幅值
    "故障模式",      # 部件发生的具体失效形式，如 裂纹、堵塞
    "故障现象",      # 故障的可观测外在表现，如 排温异常、异响
    "故障归因",      # 故障的根本原因或机理，如 热疲劳、冷却不足
    "处理措施",      # 针对故障采取的具体处理动作，如 更换喷嘴
    "维护预案",      # 预防性维护方案或检修计划，如 定期内窥镜检查方案
}


def process_chunk_ids(chunk_ids: Any) -> str:
    """
    将 chunk_ids 字段统一转换为逗号分隔的字符串。
    支持多种输入格式，处理不同版本数据的格式差异。

    参数：
        chunk_ids : 可能的类型：
                    - list  → 逐项转为字符串后逗号连接，如 [0,3,7] → "0,3,7"
                    - int / float → 直接转字符串
                    - str（JSON 数组格式）→ 解析后逗号连接，如 "[0,3]" → "0,3"
                    - str（普通字符串）→ 原样返回
                    - None → 返回 ""

    返回：
        str : 逗号分隔的 chunk_id 字符串
    """
    if chunk_ids is None:
        return ""

    if isinstance(chunk_ids, list):
        return ",".join(str(chunk_id) for chunk_id in chunk_ids)
    elif isinstance(chunk_ids, (int, float)):
        return str(chunk_ids)
    elif isinstance(chunk_ids, str):
        if chunk_ids.startswith('[') and chunk_ids.endswith(']'):
            try:
                ids_list = json.loads(chunk_ids)
                if isinstance(ids_list, list):
                    return ",".join(str(item) for item in ids_list)
            except json.JSONDecodeError:
                pass
        return chunk_ids
    else:
        return str(chunk_ids)


def filter_entities_to_csv(input_file: str, output_file: str):
    """
    读取合并后的实体 JSON，按运营域白名单过滤类型，导出为 CSV 文件。

    输入：
        input_file  (str) : merge_entities 生成的实体 JSON 文件路径
                            格式：list[dict]，必填字段：entity_name, entity_type

    输出：
        output_file (str) : 过滤后的 CSV 文件（UTF-8 with BOM）
                            表头：实体名称, 实体类型, chunk_ids
                            仅写入 allowed_entity_types 中的实体
    """
    try:
        with open(input_file, 'r', encoding='utf-8') as json_file:
            data = json.load(json_file)

        total_count = len(data)
        filtered_count = 0

        with open(output_file, 'w', newline='', encoding='utf-8-sig', errors='replace') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['实体名称', '实体类型', 'chunk_ids'])

            for item in data:
                entity_name = item['entity_name']
                entity_type = item['entity_type']

                # 白名单过滤：仅保留运营域定义的 11 种类型
                if entity_type in allowed_entity_types:
                    chunk_ids = process_chunk_ids(item.get('chunk_ids', []))
                    writer.writerow([entity_name, entity_type, chunk_ids])
                    filtered_count += 1

        print(f" 处理完成！")
        print(f" 统计信息:")
        print(f"   总共实体数: {total_count}")
        print(f"   过滤后实体数: {filtered_count}")
        print(f"   过滤率: {filtered_count/total_count*100 if total_count else 0:.1f}%")
        print(f" CSV文件已生成: {output_file}")

    except Exception as e:
        print(f" 错误: 处理文件时发生异常: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='过滤实体数据并导出到CSV文件，支持chunk_ids数组')
    parser.add_argument('--input', '-i', required=True, help='输入的JSON文件路径')
    parser.add_argument('--output', '-o', required=True, help='输出的CSV文件路径')
    args = parser.parse_args()

    print(f" 开始处理实体数据...")
    print(f"   允许的实体类型: {len(allowed_entity_types)}种")
    filter_entities_to_csv(args.input, args.output)


if __name__ == "__main__":
    main()
