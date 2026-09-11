"""
neo4j_manage_relation.py —— 关系边 Neo4j 导入模块（ops 版）

与 maint/neo4j_manage_relation.py 的区别：
    移除了 sanitize_property_key() 方法（已废弃，主流程不使用）。
    配置通过 apply_domain_config("er") 动态注入。


职责：
    读取关系 CSV 文件，以增量 Upsert 模式将关系边写入 Neo4j 图数据库，
    并追踪每条关系的来源文档和 chunk_id。

输入（RelationshipImporter.import_relationships_from_csv）：
    csv_files   (list[str]) : extract_relations 输出的关系 CSV 文件路径列表
                              CSV 表头：head_entity, relation, tail_entity, chunk_id
                              relation 格式为 "关系类型(具体动词)"，如 "发生(出现)"
    source_file (str)       : 原始文档文件名（含扩展名），用于来源追踪

输出（写入 Neo4j）：
    关系（:RELATION）属性：
        type         (str)       : 关系主类型（如 "发生"）
        subType      (str)       : 关系子类型/动词（如 "出现"）
        fullType     (str)       : 完整关系字符串（如 "发生(出现)"）
        source_files (list[str]) : 来源文档列表（多文档增量追加）
        locations    (str)       : JSON 字符串，格式为：
                                   {"文档名": [chunk_id, ...], ...}
        first_seen   (int)       : 首次写入时间戳（毫秒）
        updated_at   (int)       : 最后更新时间戳（毫秒）

    关系方向：(head:实体) -[:RELATION]-> (tail:实体)
    MERGE 键：(head_name, rel_type, rel_subtype, tail_name)，唯一确定一条关系

有效性校验：
    头实体和尾实体均须在 Neo4j 中已存在（:实体 节点），否则该关系被跳过。
    缺失头/尾/双方时分别统计计数并打印汇总。

增量策略：
    使用 MERGE（Upsert）模式：
        - 已存在的关系：追加新文档的 chunk_ids 到 locations，更新 source_files
        - 不存在的关系：创建新关系边

二次开发提示：
    - 新增关系属性：在 import_query 的 SET 子句中添加
    - 修改关系解析规则：调整 parse_relationship_type 函数
    - 连接配置：修改 maint_config.json 中的 neo4j 配置块
"""

from neo4j import GraphDatabase
import os
import re
import traceback
import json
from datetime import datetime
from config_loader import SETTINGS

# ================= 配置读取 =================
neo4j_conf = SETTINGS["neo4j"]
URI = neo4j_conf["uri"]           # Neo4j Bolt 连接地址
USERNAME = neo4j_conf["user"]     # Neo4j 用户名
PASSWORD = neo4j_conf["password"] # Neo4j 密码
# ===========================================


class RelationshipImporter:
    """
    批量关系边导入器，负责关系 CSV → Neo4j 的增量 Upsert 流程。
    """

    def __init__(self, uri, username, password):
        """
        初始化 Neo4j 驱动连接。

        参数：
            uri      (str) : Bolt 协议地址
            username (str) : 数据库用户名
            password (str) : 数据库密码
        """
        self.driver = GraphDatabase.driver(uri, auth=(username, password))

    def close(self):
        """关闭 Neo4j 驱动连接，释放资源。应在 finally 块中调用。"""
        self.driver.close()

    def sanitize_property_key(self, filename):
        """
        将文件名转换为合法的 Neo4j 属性名（旧版接口，当前主流程未使用）。

        参数：
            filename (str) : 原始文件名

        返回：
            str : 格式为 "<clean_name>_chunk_ids" 的属性名
        """
        basename = os.path.basename(filename)
        name_without_ext = os.path.splitext(basename)[0]
        clean_name = re.sub(r'\W+', '_', name_without_ext)
        if clean_name[0].isdigit():
            clean_name = "file_" + clean_name
        return f"{clean_name}_chunk_ids"

    def parse_relationship_type(self, relation_str):
        """
        解析关系字符串为结构化字典。
        支持两种格式：
            "发生(出现)"   → {"type": "发生", "subType": "出现", "fullType": "发生(出现)"}
            "包括"         → {"type": "包括", "subType": "",     "fullType": "包括"}

        参数：
            relation_str (str) : CSV 中的关系字段，格式为 "类型(动词)" 或 "类型"

        返回：
            dict : {"type": str, "subType": str, "fullType": str}
        """
        match = re.match(r'^(.+)\((.+)\)$', relation_str)
        if match:
            return {
                'type': match.group(1).strip(),
                'subType': match.group(2).strip(),
                'fullType': relation_str.strip()
            }
        else:
            return {
                'type': relation_str.strip(),
                'subType': '',
                'fullType': relation_str.strip()
            }

    def parse_relationship_csv(self, file_path):
        """
        解析关系 CSV 文件，容忍单行格式错误。

        输入：
            file_path (str) : extract_relations 输出的关系 CSV 文件路径
                              表头：head_entity, relation, tail_entity, chunk_id

        输出：
            list[dict]，每项格式：
            {
                "head_entity"   : str,  # 头实体名称
                "relation"      : str,  # 原始关系字符串（如 "发生(出现)"）
                "relation_info" : dict, # parse_relationship_type 解析结果
                "tail_entity"   : str,  # 尾实体名称
                "chunk_id"      : int   # 来源 chunk_id（整数）
            }
            字段不足（< 4）或 chunk_id 非数字的行打印警告后跳过。
        """
        data = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                headers = f.readline().strip()  # 跳过表头行
                for line_num, line in enumerate(f, 2):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        parts = line.split(',')
                        if len(parts) < 4:
                            print(f"警告: 第{line_num}行字段不足: {line}")
                            continue

                        head_entity = parts[0].strip()
                        relation = parts[1].strip()
                        tail_entity = parts[2].strip()
                        chunk_id = parts[3].strip()

                        relation_info = self.parse_relationship_type(relation)

                        try:
                            chunk_id_int = int(chunk_id)
                        except ValueError:
                            print(f"警告: 第{line_num}行无效的chunk_id: {chunk_id}")
                            continue

                        data.append({
                            'head_entity': head_entity,
                            'relation': relation,
                            'relation_info': relation_info,
                            'tail_entity': tail_entity,
                            'chunk_id': chunk_id_int
                        })
                    except Exception as e:
                        print(f"解析第{line_num}行时出错: {e}")
                        print(f"   行内容: {line}")
        except Exception as e:
            print(f"读取文件失败 {file_path}: {e}")
        return data

    def import_relationships_from_csv(self, csv_files, source_file=None):
        """
        批量导入多个关系 CSV 文件（增量 Upsert 模式）。

        输入：
            csv_files   (list[str]) : 关系 CSV 文件路径列表
            source_file (str)       : 原始文档文件名，写入 locations 和 source_files 字段

        返回：
            int : 本次成功导入的关系总数

        说明：
            文件不存在时打印警告并跳过，不中断整体流程。
        """
        with self.driver.session() as session:
            total_relationships = 0
            for csv_file in csv_files:
                if not os.path.exists(csv_file):
                    print(f"文件不存在: {csv_file}")
                    continue

                actual_file_identity = source_file if source_file else os.path.basename(csv_file)
                print(f"\n正在导入关系文件: {csv_file}")
                file_relationships = self._import_single_relationship_file(session, csv_file, actual_file_identity)
                print(f"从 {os.path.basename(csv_file)} 处理 {file_relationships} 个关系")
                total_relationships += file_relationships
            return total_relationships

    def _import_single_relationship_file(self, session, csv_file_path, file_identity):
        """
        将单个关系 CSV 文件以增量 Upsert 方式写入 Neo4j。

        处理逻辑（每条关系）：
            1. 校验头实体和尾实体是否在 Neo4j 中已存在
            2. 查询已有关系的 locations 和 source_files
            3. 追加当前 chunk_id 到 locations 字典
            4. 执行 MERGE + SET（Upsert）写入关系

        参数：
            session          : Neo4j Session 对象
            csv_file_path    (str) : 关系 CSV 文件路径
            file_identity    (str) : 原始文档文件名（用于 locations key）

        返回：
            int : 成功写入的关系数量（跳过的不计入）
        """
        try:
            data = self.parse_relationship_csv(csv_file_path)
            print(f"读取到 {len(data)} 行关系数据")
            actual_file_identity = file_identity if file_identity else os.path.basename(csv_file_path)

            file_relationships = 0
            success_count, skip_count = 0, 0
            missing_head_count, missing_tail_count, missing_both_count = 0, 0, 0

            for index, row in enumerate(data):
                head_entity = row['head_entity']
                relation_info = row['relation_info']
                tail_entity = row['tail_entity']
                chunk_id = row['chunk_id']

                # ── Step 1：校验头尾实体是否存在于图谱中 ──
                check_head_query = "MATCH (head:实体 {name: $name}) RETURN head"
                check_tail_query = "MATCH (tail:实体 {name: $name}) RETURN tail"

                head_exists = session.run(check_head_query, name=head_entity).single() is not None
                tail_exists = session.run(check_tail_query, name=tail_entity).single() is not None

                # 头/尾/双方缺失时跳过并统计
                if not head_exists and not tail_exists:
                    missing_both_count += 1
                    skip_count += 1
                    continue
                elif not head_exists:
                    missing_head_count += 1
                    skip_count += 1
                    continue
                elif not tail_exists:
                    missing_tail_count += 1
                    skip_count += 1
                    continue

                # ── Step 2：查询已有关系的 locations 和 source_files ──
                fetch_query = """
                MATCH (head:实体 {name: $head_name})-[r:RELATION {type: $rel_type, subType: $rel_subtype}]->(tail:实体 {name: $tail_name})
                RETURN r.locations AS locations, r.source_files AS source_files
                """
                record = session.run(fetch_query,
                                     head_name=head_entity,
                                     tail_name=tail_entity,
                                     rel_type=relation_info['type'],
                                     rel_subtype=relation_info['subType']).single()

                locations_dict = {}
                source_files = []

                if record:
                    loc_str = record["locations"]
                    if loc_str:
                        try:
                            locations_dict = json.loads(loc_str)
                        except Exception:
                            pass
                    sf = record["source_files"]
                    if sf:
                        source_files = list(sf)

                # ── Step 3：追加当前 chunk_id 到 locations ──
                if actual_file_identity not in locations_dict:
                    locations_dict[actual_file_identity] = []
                if chunk_id not in locations_dict[actual_file_identity]:
                    locations_dict[actual_file_identity].append(chunk_id)

                locations_str = json.dumps(locations_dict, ensure_ascii=False)

                if actual_file_identity not in source_files:
                    source_files.append(actual_file_identity)

                # ── Step 4：MERGE + SET 写入关系（Upsert）──
                import_query = """
                MATCH (head:实体 {name: $head_name})
                MATCH (tail:实体 {name: $tail_name})
                MERGE (head)-[r:RELATION {type: $rel_type, subType: $rel_subtype}]->(tail)
                SET
                    r.fullType = $rel_fulltype,
                    r.first_seen = coalesce(r.first_seen, timestamp()),
                    r.updated_at = timestamp(),
                    r.source_files = $source_files,
                    r.locations = $locations_str
                """

                session.run(import_query,
                            head_name=head_entity,
                            tail_name=tail_entity,
                            rel_type=relation_info['type'],
                            rel_subtype=relation_info['subType'],
                            rel_fulltype=relation_info['fullType'],
                            source_files=source_files,
                            locations_str=locations_str)

                file_relationships += 1
                success_count += 1

                if file_relationships % 100 == 0:
                    print(f"已处理 {file_relationships} 个关系...")

            print(f"   处理结果: 成功 {success_count}, 跳过 {skip_count}")
            return file_relationships

        except Exception as e:
            print(f"导入关系文件 {csv_file_path} 时出错: {e}")
            traceback.print_exc()
            return 0

    def show_relationship_statistics(self):
        """查询并打印当前 Neo4j 数据库的关系统计信息（用于导入后验证）。"""
        with self.driver.session() as session:
            result = session.run("MATCH ()-[r:RELATION]-() RETURN count(r) as total_relationships")
            total_relationships = result.single()["total_relationships"]

            print(f"\n关系类型分布:")
            result = session.run("""
                MATCH ()-[r:RELATION]-()
                RETURN r.type as main_type, r.subType as sub_type, count(r) as count
                ORDER BY count DESC
            """)
            for record in result:
                if record['sub_type']:
                    print(f"  {record['main_type']}({record['sub_type']}): {record['count']} 个")
                else:
                    print(f"  {record['main_type']}: {record['count']} 个")

            print(f"\n多来源关系 (出现在 >1 个文件中):")
            result = session.run("""
                MATCH (head)-[r:RELATION]->(tail)
                WHERE size(r.source_files) > 1
                RETURN head.name as head, r.type as main_type, r.subType as sub_type, tail.name as tail,
                       r.source_files as files
                LIMIT 8
            """)

            multi_count = 0
            for record in result:
                relation_str = f"{record['main_type']}({record['sub_type']})" if record['sub_type'] else record['main_type']
                print(f"  '{record['head']}' --[{relation_str}]--> '{record['tail']}': {record['files']}")
                multi_count += 1
            if multi_count == 0:
                print("   没有发现多来源关系")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="输入关系CSV文件")
    args = parser.parse_args()

    importer = RelationshipImporter(URI, USERNAME, PASSWORD)
    try:
        relationship_files = [args.file]
        print(" 开始批量导入关系...")
        total_relationships = importer.import_relationships_from_csv(relationship_files)
        importer.show_relationship_statistics()
        print(f"\n 关系导入完成！总共处理了 {total_relationships} 个关系")
    except Exception as e:
        print(f" 关系导入过程出错: {e}")
    finally:
        importer.close()
