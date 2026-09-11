"""
clean_data.py —— 数据清理工具模块（ops 专属）

职责：
    对 Neo4j 图数据库和 Elasticsearch 向量索引进行数据清理操作，
    支持按文件名关键字精准删除和全量清空两种模式。

输入（命令行参数）：
    --keyword/-k : 文件名关键字（字符串），精准清理包含该关键字的所有相关数据
                   - Neo4j：locations JSON 中包含该关键字的节点和关系
                   - ES：source_files 字段包含该关键字的向量文档及任务状态记录
    --all/-a     : 全量清空（危险操作），清除 Neo4j 全部节点/关系 + ES 全部索引

输出：
    无文件输出，直接修改 Neo4j 和 Elasticsearch 数据库。
    精准清理（--keyword）的处理策略：
        - 节点/关系只被该文件引用 → 彻底删除（DETACH DELETE）
        - 节点/关系被多个文件共享 → 安全解绑（从 locations 中移除该文件的条目）

精准清理的判断逻辑：
    locations 字段为 JSON 字符串，格式：{"文档名": [chunk_id, ...], ...}
    若 locations 中移除目标关键字后为空字典 → 彻底删除节点/关系
    若 locations 中移除目标关键字后仍有其他文档 → 更新 locations，保留节点/关系

与 maint 的关系：
    maint 目录下也有 clean_data.py，逻辑相同，但配置加载方式不同：
    - maint 版：from config_loader import SETTINGS（自动加载 maint_config.json）
    - ops  版：from config_loader import apply_domain_config，动态注入域配置

二次开发提示：
    - 修改清理的 ES 索引名：调整 config_all.json 中对应域的 es_index / es_task 配置
    - 新增清理目标（如 ES 历史索引）：在 clean_es_by_keyword() 中添加对应逻辑
"""

import argparse
import json
from neo4j import GraphDatabase
from elasticsearch import Elasticsearch

# 通过域配置动态注入 neo4j uri 和 es index 配置
from config_loader import apply_domain_config
SETTINGS = apply_domain_config(app_type="er")

# ================= 配置区域 =================
neo4j_conf = SETTINGS["neo4j"]
NEO4J_URI  = neo4j_conf["uri"]
NEO4J_USER = neo4j_conf["user"]
NEO4J_PASS = neo4j_conf["password"]

es_conf  = SETTINGS["elasticsearch"]
ES_HOSTS = es_conf["hosts"]
ES_USER  = es_conf["user"]
ES_PASS  = es_conf["password"]

# 动态读取向量库和任务状态库名称（由 apply_domain_config 注入）
ES_INDEX   = es_conf.get("index_name", "ops_chunks_knowledge")
TASK_INDEX = es_conf.get("task_index", "ops_pipeline_tasks")
# =====================================================================


class Cleaner:
    """
    数据清理器：封装 Neo4j 和 ES 的精准删除与全量清空操作。
    """

    def __init__(self):
        """初始化 Neo4j 驱动和 ES 客户端连接。"""
        print("正在连接数据库...")
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
        self.es = Elasticsearch(
            ES_HOSTS,
            basic_auth=(ES_USER, ES_PASS),
            request_timeout=30
        )

    def close(self):
        """关闭 Neo4j 驱动连接，释放资源。应在 finally 块中调用。"""
        self.driver.close()

    def clean_neo4j_by_keyword(self, keyword):
        """
        精准删除 Neo4j 中与指定文件名关键字相关的节点和关系。

        处理逻辑：
            1. 查询 locations 字段（JSON 字符串）包含该关键字的所有关系
            2. 从 locations 中移除该关键字对应的 key
            3. 若 locations 为空 → 彻底删除关系；否则更新 locations
            4. 对节点执行相同逻辑（节点用 DETACH DELETE 级联删除孤立节点）

        参数：
            keyword (str) : 文件名关键字，如 "test_engine" 或 UUID 前缀

        输出：
            打印精准清理统计：彻底删除数量 / 安全解绑数量
        """
        node_deleted, node_downgraded = 0, 0
        rel_deleted, rel_downgraded = 0, 0

        with self.driver.session() as session:
            # ── 1. 处理关系（Relationships）──────────────────────
            rels = session.run(
                "MATCH ()-[r]->() WHERE r.locations CONTAINS $keyword RETURN elementId(r) AS id, r.locations AS locs",
                keyword=keyword
            ).data()

            for rel in rels:
                rel_id = rel["id"]
                try:
                    locs_dict = json.loads(rel["locs"])
                    # 找出所有包含该关键字的 key
                    keys_to_remove = [k for k in locs_dict.keys() if keyword in k]
                    if not keys_to_remove:
                        continue

                    for k in keys_to_remove:
                        del locs_dict[k]

                    if not locs_dict:
                        # locations 为空 → 该关系仅被此文件引用 → 彻底删除
                        session.run("MATCH ()-[r]->() WHERE elementId(r) = $id DELETE r", id=rel_id)
                        rel_deleted += 1
                    else:
                        # locations 仍有其他文件 → 安全解绑（仅更新 locations）
                        new_locs_str = json.dumps(locs_dict, ensure_ascii=False)
                        session.run(
                            "MATCH ()-[r]->() WHERE elementId(r) = $id SET r.locations = $new_locs",
                            id=rel_id, new_locs=new_locs_str
                        )
                        rel_downgraded += 1
                except Exception as e:
                    print(f"解析关系 JSON 失败: {e}")

            # ── 2. 处理节点（Nodes）─────────────────────────────
            nodes = session.run(
                "MATCH (n) WHERE n.locations CONTAINS $keyword RETURN elementId(n) AS id, n.locations AS locs",
                keyword=keyword
            ).data()

            for node in nodes:
                node_id = node["id"]
                try:
                    locs_dict = json.loads(node["locs"])
                    keys_to_remove = [k for k in locs_dict.keys() if keyword in k]
                    if not keys_to_remove:
                        continue

                    for k in keys_to_remove:
                        del locs_dict[k]

                    if not locs_dict:
                        # locations 为空 → 彻底删除节点（DETACH 级联删除关联的关系）
                        session.run("MATCH (n) WHERE elementId(n) = $id DETACH DELETE n", id=node_id)
                        node_deleted += 1
                    else:
                        new_locs_str = json.dumps(locs_dict, ensure_ascii=False)
                        session.run(
                            "MATCH (n) WHERE elementId(n) = $id SET n.locations = $new_locs",
                            id=node_id, new_locs=new_locs_str
                        )
                        node_downgraded += 1
                except Exception as e:
                    print(f"解析节点 JSON 失败: {e}")

        print(f" [Neo4j] 精准清理完成 '{keyword}':")
        print(f"   - 节点: 彻底删除 {node_deleted} 个, 安全解绑 {node_downgraded} 个")
        print(f"   - 关系: 彻底删除 {rel_deleted} 条, 安全解绑 {rel_downgraded} 条")

    def clean_neo4j_all(self):
        """
        全量清空 Neo4j 数据库的所有节点和关系（危险操作，不可恢复）。

        输出：
            打印删除的节点数和关系数统计。
        """
        query = "MATCH (n) DETACH DELETE n"
        with self.driver.session() as session:
            result = session.run(query)
            summary = result.consume()
            print(f" [Neo4j] 全库已清空! 删除节点: {summary.counters.nodes_deleted}, 关系: {summary.counters.relationships_deleted}")

    def clean_es_by_keyword(self, keyword):
        """
        精准删除 ES 中 source_files 包含指定关键字的向量文档及任务状态记录。

        处理范围：
            1. 向量索引（ES_INDEX）：删除 source_files 字段包含 keyword 的文档
            2. 任务状态索引（TASK_INDEX）：删除 document_name 字段包含 keyword 的记录

        参数：
            keyword (str) : 文件名关键字

        输出：
            打印各索引的删除数量统计。
        """
        # 1. 清理向量数据
        if not self.es.indices.exists(index=ES_INDEX):
            print(f" [ES] 索引 {ES_INDEX} 不存在，跳过向量清理。")
        else:
            query = {
                "query": {
                    "wildcard": {
                        "source_files": f"*{keyword}*"
                    }
                }
            }
            resp = self.es.delete_by_query(index=ES_INDEX, body=query, ignore_unavailable=True)
            print(f" [ES] 已删除包含 '{keyword}' 的向量数据: {resp.get('deleted', 0)} 条")

        # 2. 清理任务状态记录
        if self.es.indices.exists(index=TASK_INDEX):
            query_task = {"query": {"wildcard": {"document_name": f"*{keyword}*"}}}
            resp_task = self.es.delete_by_query(index=TASK_INDEX, body=query_task, ignore_unavailable=True)
            print(f" [ES] 已删除包含 '{keyword}' 的任务状态记录: {resp_task.get('deleted', 0)} 条")

    def clean_es_all(self):
        """
        全量删除 ES 中的向量索引和任务状态索引（危险操作，不可恢复）。

        处理范围：
            1. 向量索引（ES_INDEX）
            2. 任务状态索引（TASK_INDEX）

        输出：
            打印各索引的删除状态。
        """
        # 1. 删除向量索引
        if self.es.indices.exists(index=ES_INDEX):
            self.es.indices.delete(index=ES_INDEX)
            print(f" [ES] 向量索引 {ES_INDEX} 已完全删除。")
        else:
            print(f" [ES] 向量索引 {ES_INDEX} 不存在。")

        # 2. 删除任务状态索引
        if self.es.indices.exists(index=TASK_INDEX):
            self.es.indices.delete(index=TASK_INDEX)
            print(f" [ES] 任务状态索引 {TASK_INDEX} 已完全删除。")


def main():
    parser = argparse.ArgumentParser(description="数据清理工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--keyword", "-k", help="要删除的文件名关键字（如 UUID 前缀）")
    group.add_argument("--all", "-a", action="store_true", help="⚠️ 危险：删除所有数据（Neo4j + ES）")

    args = parser.parse_args()

    cleaner = Cleaner()
    try:
        if args.all:
            print(" 正在执行全量删除...")
            cleaner.clean_neo4j_all()
            cleaner.clean_es_all()
        elif args.keyword:
            print(f" 正在清理包含 '{args.keyword}' 的数据...")
            cleaner.clean_neo4j_by_keyword(args.keyword)
            cleaner.clean_es_by_keyword(args.keyword)
    except Exception as e:
        print(f" 发生错误: {e}")
    finally:
        cleaner.close()


if __name__ == "__main__":
    main()
