"""
entities_json_to_csv.py —— 实体类型过滤与 CSV 导出模块

职责：
    从合并后的实体 JSON 文件中，过滤出符合「人机料法环」Schema 的实体类型，
    并将结果导出为 CSV 文件，供后续 system_nodes_add 和 Neo4j 导入使用。

输入（filter_entities_to_csv）：
    input_file  (str) : merge_entities 生成的实体 JSON 文件路径
                        文件格式为 list[dict]，每项包含：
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
    仅保留 allowed_entity_types 中定义的 11 种实体类型，其余丢弃。

二次开发提示：
    - 新增/删除实体类型：修改 allowed_entity_types 集合
    - 修改输出列：调整 filter_entities_to_csv 中的 writer.writerow 调用
    - 当前过滤率约为实体总数的 60%~80%（取决于 LLM 抽取质量）
"""

import json
import csv
import argparse
from typing import List, Dict, Set, Any

# ══════════════════════════════════════════════════════════════════
# 实体类型白名单（对齐甲方「人机料法环」五维度 Schema）
# 仅此集合内的类型会被保留写入 CSV，其余类型全部过滤。
#
# 二次开发：如需新增领域实体类型，在此处添加对应字符串即可。
# ══════════════════════════════════════════════════════════════════
allowed_entity_types = {
    # 【机】维度 —— 三层设备层级
    "系统",
    "子系统",
    "部件",

    # 【人】维度
    "检修人员",

    # 【料】维度
    "操作工具",

    # 【法】维度 —— 故障分析链 + 检修方法
    "故障模式",
    "故障原因",
    "故障症状",
    "检修措施",
    "检查方法",

    # 【环】维度
    "运行数据",
}


def process_chunk_ids(chunk_ids: Any) -> str:
    """
    将 chunk_ids 字段统一转换为逗号分隔的字符串。
    支持多种输入格式，处理不同版本数据的格式差异。

    参数：
        chunk_ids : 可能的类型：
                    - list  → 逐项转为字符串后逗号连接，如 [0,3,7] → "0,3,7"
                    - int / float → 直接转字符串，如 5 → "5"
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
        # 尝试解析 JSON 数组格式的字符串（如 "[0,3,7]"）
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
    读取合并后的实体 JSON，按白名单过滤类型，导出为 CSV 文件。

    输入：
        input_file  (str) : merge_entities 生成的实体 JSON 文件路径
                            文件格式：list[dict]
                            必填字段：entity_name, entity_type
                            可选字段：chunk_ids（缺省则写空字符串）

    输出：
        output_file (str) : 过滤后的 CSV 文件（UTF-8 with BOM）
                            表头：实体名称, 实体类型, chunk_ids
                            仅写入 allowed_entity_types 中的实体

    过滤规则：
        entity_type 不在 allowed_entity_types 中的实体直接跳过，不写入 CSV。
    """
    try:
        with open(input_file, 'r', encoding='utf-8') as json_file:
            data = json.load(json_file)

        total_count = len(data)
        filtered_count = 0

        # utf-8-sig 确保 Excel 打开 CSV 时中文不乱码
        with open(output_file, 'w', newline='', encoding='utf-8-sig', errors='replace') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['实体名称', '实体类型', 'chunk_ids'])

            for item in data:
                entity_name = item['entity_name']
                entity_type = item['entity_type']

                # 类型白名单过滤
                if entity_type in allowed_entity_types:
                    chunk_ids = process_chunk_ids(item.get('chunk_ids', []))
                    writer.writerow([entity_name, entity_type, chunk_ids])
                    filtered_count += 1

        print(f" 处理完成！")
        print(f" 统计信息:")
        print(f"  总共实体数: {total_count}")
        print(f"  过滤后实体数: {filtered_count}")
        print(f"  过滤率: {filtered_count/total_count*100 if total_count else 0:.1f}%")
        print(f" CSV文件已生成: {output_file}")
        print(f"  包含 {filtered_count} 个实体")

    except FileNotFoundError:
        print(f" 错误: 输入文件不存在: {input_file}")
    except json.JSONDecodeError:
        print(f" 错误: JSON文件格式错误: {input_file}")
    except KeyError as e:
        print(f" 错误: JSON格式缺少必要字段: {e}")
    except Exception as e:
        print(f" 错误: 处理文件时发生异常: {e}")
        import traceback
        traceback.print_exc()


def main():
    """主函数，处理命令行参数"""
    parser = argparse.ArgumentParser(description='过滤实体数据并导出到CSV文件，支持chunk_ids数组')
    parser.add_argument('--input', '-i', required=True, help='输入的JSON文件路径')
    parser.add_argument('--output', '-o', required=True, help='输出的CSV文件路径')

    args = parser.parse_args()

    print(f" 开始处理实体数据...")
    print(f" 输入文件: {args.input}")
    print(f" 输出文件: {args.output}")
    print(f" 允许的实体类型: {len(allowed_entity_types)}种")

    filter_entities_to_csv(args.input, args.output)


if __name__ == "__main__":
    main()
