"""
neo4j_manage_entity.py —— 实体节点 Neo4j 导入模块（ops 版）

与 maint/neo4j_manage_entity.py 的区别：
    ENTITY_COLORS 颜色映射对应运营域的 11 种实体类型。
    配置通过 apply_domain_config("er") 动态注入，不读取固定配置文件路径。


职责：
    读取经过系统属性标注的实体 CSV，以增量 Upsert 模式将实体节点写入 Neo4j 图数据库，
    同时建立实体节点与 System 节点（系统功能维度）之间的 BELONGS_TO_SYSTEM 关系。

输入（BatchNodeImporter.import_nodes_from_csv）：
    csv_files   (list[str]) : system_nodes_add 输出的 CSV 文件路径列表
                              CSV 表头：实体名称, 实体类型, 系统属性, chunk_ids
    source_file (str)       : 原始文档文件名（含扩展名），用于 locations 和 source_files 字段

输出（写入 Neo4j）：
    节点（:实体）属性：
        name            (str)       : 实体名称
        entity_type     (str)       : 实体类型（如 "部件"）
        system_category (str)       : 系统功能维度（如 "系统"）
        color           (str)       : 可视化颜色（十六进制，按 entity_type 分配）
        source_files    (list[str]) : 来源文档文件名列表（多文档增量追加）
        locations       (str)       : JSON 字符串，格式为：
                                      {"文档名": [chunk_id, ...], ...}
        first_seen      (int)       : 首次写入时间戳（毫秒）
        updated_at      (int)       : 最后更新时间戳（毫秒）
    标签：:实体 + :<entity_type>（如 :部件）

    关系（:BELONGS_TO_SYSTEM）：
        (实体节点) -[:BELONGS_TO_SYSTEM]-> (System 节点)
        System 节点属性：name (str) = 系统功能维度名称

增量策略：
    使用 Neo4j MERGE（Upsert）模式：
        - 已存在的实体节点：更新 locations（追加新文档的 chunk_ids）和 source_files
        - 不存在的实体节点：创建新节点
        - 旧的 BELONGS_TO_SYSTEM 关系：若 system_category 发生变化则删除后重建

二次开发提示：
    - 修改节点颜色：更新 ENTITY_COLORS 字典
    - 新增节点属性：在 import query 的 SET 子句中添加
    - 修改批处理大小：调整 batch_size（当前为 1000）
    - 连接配置：修改 maint_config.json 中的 neo4j 配置块
"""

from neo4j import GraphDatabase
from config_loader import SETTINGS
import csv
import os
import re
import json
import traceback

# ================= 配置读取 =================
conf = SETTINGS["neo4j"]
URI = conf["uri"]           # Neo4j Bolt 连接地址，如 "bolt://localhost:7688"
USERNAME = conf["user"]     # Neo4j 用户名
PASSWORD = conf["password"] # Neo4j 密码
# ===========================================

# 实体类型颜色映射（用于图谱可视化）
# 二次开发：修改此字典以调整各实体类型在前端的显示颜色
# 运营域 11 种实体类型颜色映射（用于图谱可视化）
# 二次开发：修改此字典以调整各实体类型在前端的显示颜色
ENTITY_COLORS = {
    "子系统":      "#FF6B6B",
    "核心部件":    "#4ECDC4",
    "子部件":      "#45B7D1",
    "传感器":      "#96CEB4",
    "运行参数":    "#FFEAA7",
    "实时时序数据": "#DDA0DD",
    "故障模式":    "#F8C471",
    "故障现象":    "#85C1E9",
    "故障归因":    "#E74C3C",
    "处理措施":    "#52BE80",
    "维护预案":    "#BB8FCE",
}


class BatchNodeImporter:
    """
    批量实体节点导入器，负责 CSV → Neo4j 的增量 Upsert 流程。
    """

    def __init__(self, uri, username, password):
        """
        初始化 Neo4j 驱动连接。

        参数：
            uri      (str) : Bolt 协议地址，如 "bolt://localhost:7688"
            username (str) : 数据库用户名
            password (str) : 数据库密码
        """
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.total_nodes = 0

    def close(self):
        """关闭 Neo4j 驱动连接，释放资源。应在 finally 块中调用。"""
        self.driver.close()

    def sanitize_property_key(self, filename):
        """
        将文件名转换为合法的 Neo4j 属性名（旧版接口，当前主流程未使用）。
        主流程已改为 locations JSON 字符串存储方式。

        参数：
            filename (str) : 原始文件名

        返回：
            str : 格式为 "<clean_name>_chunk_ids" 的属性名
        """
        basename = os.path.basename(filename)
        name_without_ext = os.path.splitext(basename)[0]
        # 将非字母数字字符替换为下划线
        clean_name = re.sub(r'\W+', '_', name_without_ext)
        # 属性名不能以数字开头
        if clean_name[0].isdigit():
            clean_name = "file_" + clean_name
        return f"{clean_name}_chunk_ids"

    def parse_csv_robust(self, file_path):
        """
        健壮地解析实体 CSV 文件，容忍单行格式错误。

        输入：
            file_path (str) : system_nodes_add 输出的 CSV 文件路径
                              表头：实体名称, 实体类型, 系统属性, chunk_ids

        输出：
            list[dict]，每项格式：
            {
                "entity_name"     : str,       # 实体名称
                "entity_type"     : str,       # 实体类型
                "system_category" : str,       # 系统功能维度
                "chunk_ids"       : list[int]  # 来源 chunk_id 列表（整数）
            }
            解析失败的行打印警告后跳过，不中断整体流程。
        """
        data = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header:
                    return []

                for line_num, row in enumerate(reader, 2):
                    if not row or len(row) < 3:
                        continue

                    try:
                        entity_name = row[0].strip()
                        entity_type = row[1].strip()
                        system_category = row[2].strip()

                        # 解析第 4 列及之后的 chunk_ids（可能为逗号分隔的字符串）
                        chunk_ids = []
                        if len(row) > 3:
                            for col in row[3:]:
                                for id_str in col.split(','):
                                    id_str = id_str.strip()
                                    if id_str and id_str.isdigit():
                                        chunk_ids.append(int(id_str))

                        data.append({
                            'entity_name': entity_name,
                            'entity_type': entity_type,
                            'system_category': system_category,
                            'chunk_ids': chunk_ids
                        })
                    except Exception as e:
                        print(f"  警告: 第{line_num}行解析失败: {e}")

        except Exception as e:
            print(f" 无法读取文件 {file_path}: {e}")

        return data

    def _import_single_file(self, session, csv_file_path, original_source_name=None):
        """
        将单个 CSV 文件的实体数据以增量 Upsert 方式写入 Neo4j。

        处理逻辑（每个实体）：
            1. 查询 Neo4j 中是否已存在同名同类型节点，读取现有 locations 和 source_files
            2. 追加新文档的 chunk_ids 到 locations 字典
            3. 执行 MERGE + SET，更新节点属性（包括颜色、系统维度、时间戳）
            4. 若 system_category 有变化，删除旧的 BELONGS_TO_SYSTEM 关系后重建

        参数：
            session              : Neo4j Session 对象
            csv_file_path  (str) : 实体 CSV 文件路径
            original_source_name (str) : 原始文档文件名（优先使用此名而非 CSV 文件名）

        返回：
            int : 本次处理的节点数量
        """
        data = self.parse_csv_robust(csv_file_path)
        if not data:
            print(f"  文件 {csv_file_path} 没有有效数据")
            return 0

        print(f" 从文件读取到 {len(data)} 个实体，准备执行增量更新...")
        # 优先使用原始文档文件名作为 locations 字典的 key
        actual_file_identity = original_source_name if original_source_name else os.path.basename(csv_file_path)

        file_nodes_count = 0
        batch_size = 1000  # 每批处理节点数，可按服务器性能调整

        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]

            for row in batch:
                entity_name = row['entity_name']
                entity_type = row['entity_type']
                system_cat = row['system_category']
                chunk_ids = row['chunk_ids']

                # 根据实体类型查找颜色，未定义则使用默认蓝色
                color = ENTITY_COLORS.get(entity_type, "#68BDF6")
                # 将实体类型转为合法的 Neo4j 标签（去除特殊字符）
                safe_label = re.sub(r'[^\w\u4e00-\u9fa5]+', '_', entity_type)

                # ── Step 1：查询现有节点的 locations 和 source_files ──
                fetch_query = """
                MATCH (n:实体 {name: $name, entity_type: $entity_type})
                RETURN n.locations AS locations, n.source_files AS source_files
                """
                record = session.run(fetch_query, name=entity_name, entity_type=entity_type).single()

                locations_dict = {}
                source_files = []

                if record:
                    # 解析已有的 locations JSON 字符串
                    loc_str = record["locations"]
                    if loc_str:
                        try:
                            locations_dict = json.loads(loc_str)
                        except Exception:
                            pass
                    sf = record["source_files"]
                    if sf:
                        source_files = list(sf)

                # ── Step 2：追加本次文档的 chunk_ids ──
                locations_dict[actual_file_identity] = chunk_ids
                locations_str = json.dumps(locations_dict, ensure_ascii=False)

                if actual_file_identity not in source_files:
                    source_files.append(actual_file_identity)

                # ── Step 3：执行 MERGE + SET（Upsert）+ 关系更新 ──
                query = f"""
                MERGE (n:实体 {{name: $name, entity_type: $entity_type}})
                SET
                    n.first_seen = coalesce(n.first_seen, timestamp()),
                    n.updated_at = timestamp(),
                    n.color = $color,
                    n.system_category = $system_cat,
                    n.source_files = $source_files,
                    n.locations = $locations_str,
                    n:`{safe_label}`

                WITH n
                OPTIONAL MATCH (n)-[r:BELONGS_TO_SYSTEM]->(old_s:System)
                WHERE old_s.name <> $system_cat AND $system_cat <> ''
                DELETE r

                WITH n
                FOREACH (_ IN CASE WHEN $system_cat <> '' AND $system_cat <> '其他' THEN [1] ELSE [] END |
                    MERGE (sys:System {{name: $system_cat}})
                    MERGE (n)-[:BELONGS_TO_SYSTEM]->(sys)
                )
                """

                session.run(query,
                            name=entity_name,
                            entity_type=entity_type,
                            system_cat=system_cat,
                            source_files=source_files,
                            locations_str=locations_str,
                            color=color)

                file_nodes_count += 1
        return file_nodes_count

    def import_nodes_from_csv(self, csv_files, source_file=None):
        """
        批量导入多个 CSV 文件的实体节点（增量 Upsert 模式）。

        输入：
            csv_files   (list[str]) : 实体 CSV 文件路径列表
            source_file (str)       : 原始文档文件名，写入 locations 和 source_files 字段

        说明：
            - 已存在的实体节点：更新 locations、source_files 和时间戳
            - 不存在的实体节点：创建新节点
            - 不存在的文件路径：打印警告后跳过
        """
        with self.driver.session() as session:
            print(" 正在以 [增量更新/Upsert] 模式运行...")
            print("   (注意：已存在的实体会被更新属性，新实体会被创建，旧数据保留)")
            for csv_file in csv_files:
                if not os.path.exists(csv_file):
                    print(f"\n 文件不存在，跳过: {csv_file}")
                    continue
                print(f"\n 正在处理文件: {csv_file}")
                count = self._import_single_file(session, csv_file, source_file)
                print(f" 文件处理完成，涉及 {count} 个节点")

    def show_import_statistics(self):
        """查询并打印当前 Neo4j 数据库的节点和关系统计信息（用于导入后验证）。"""
        with self.driver.session() as session:
            print(f"\n{'='*40}\n 当前数据库统计\n{'='*40}")
            total = session.run("MATCH (n:实体) RETURN count(n) as c").single()["c"]
            print(f"总实体节点数: {total}")
            sys_total = session.run("MATCH (s:System) RETURN count(s) as c").single()["c"]
            print(f"总系统分类节点数: {sys_total}")
            rel_total = session.run("MATCH ()-[r:BELONGS_TO_SYSTEM]->() RETURN count(r) as c").single()["c"]
            print(f"实体-系统关系数: {rel_total}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="输入经过系统分类的实体CSV文件")
    args = parser.parse_args()

    importer = BatchNodeImporter(URI, USERNAME, PASSWORD)
    try:
        csv_files = [args.file]
        print(" 开始增量导入任务...")
        importer.import_nodes_from_csv(csv_files)
        importer.show_import_statistics()
        print("\n 完成！数据库已更新。")
    except Exception as e:
        print(f" 程序发生严重错误: {e}")
        traceback.print_exc()
    finally:
        importer.close()
