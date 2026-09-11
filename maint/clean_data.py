import argparse
import json
from neo4j import GraphDatabase
from elasticsearch import Elasticsearch
from config_loader import SETTINGS  

# ================= 配置区域 (已由 config.json 接管) =================
neo4j_conf = SETTINGS["neo4j"]
NEO4J_URI = neo4j_conf["uri"]
NEO4J_USER = neo4j_conf["user"]
NEO4J_PASS = neo4j_conf["password"]

es_conf = SETTINGS["elasticsearch"]
ES_HOSTS = es_conf["hosts"] 
ES_USER = es_conf["user"]
ES_PASS = es_conf["password"]
ES_INDEX = es_conf["index_name"]
# =====================================================================

class Cleaner:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
        self.es = Elasticsearch(
            ES_HOSTS, 
            basic_auth=(ES_USER, ES_PASS), 
            request_timeout=30
        )

    def close(self):
        self.driver.close()

    def clean_neo4j_by_keyword(self, keyword):
        """精准删除 Neo4j 中关联了特定关键字的节点和关系（处理 locations JSON 字符串）"""
        
        node_deleted, node_downgraded = 0, 0
        rel_deleted, rel_downgraded = 0, 0
        
        with self.driver.session() as session:
            # ================= 1. 处理关系 (Relationships) =================
            # 找出所有 locations 字符串中包含 keyword 的关系
            rels = session.run("MATCH ()-[r]->() WHERE r.locations CONTAINS $keyword RETURN elementId(r) AS id, r.locations AS locs", keyword=keyword).data()
            
            for rel in rels:
                rel_id = rel["id"]
                try:
                    locs_dict = json.loads(rel["locs"])
                    # 找到需要删除的键 (比如 test_vllm.md)
                    keys_to_remove = [k for k in locs_dict.keys() if keyword in k]
                    if not keys_to_remove: continue
                        
                    for k in keys_to_remove:
                        del locs_dict[k]
                        
                    if not locs_dict:
                        # 字典空了，说明这个关系只属于这篇文档，直接彻底删除
                        session.run("MATCH ()-[r]->() WHERE elementId(r) = $id DELETE r", id=rel_id)
                        rel_deleted += 1
                    else:
                        # 字典还有其他文档，转回 JSON 字符串并更新（安全解绑降级）
                        new_locs_str = json.dumps(locs_dict, ensure_ascii=False)
                        session.run("MATCH ()-[r]->() WHERE elementId(r) = $id SET r.locations = $new_locs", id=rel_id, new_locs=new_locs_str)
                        rel_downgraded += 1
                except Exception as e:
                    print(f"解析关系 JSON 失败: {e}")

            # ================= 2. 处理节点 (Nodes) =================
            # 找出所有 locations 字符串中包含 keyword 的节点
            nodes = session.run("MATCH (n) WHERE n.locations CONTAINS $keyword RETURN elementId(n) AS id, n.locations AS locs", keyword=keyword).data()
            
            for node in nodes:
                node_id = node["id"]
                try:
                    locs_dict = json.loads(node["locs"])
                    keys_to_remove = [k for k in locs_dict.keys() if keyword in k]
                    if not keys_to_remove: continue
                        
                    for k in keys_to_remove:
                        del locs_dict[k]
                        
                    if not locs_dict:
                        # 字典空了，直接彻底删除节点
                        session.run("MATCH (n) WHERE elementId(n) = $id DETACH DELETE n", id=node_id)
                        node_deleted += 1
                    else:
                        # 字典还有其他文档，转回 JSON 字符串并更新
                        new_locs_str = json.dumps(locs_dict, ensure_ascii=False)
                        session.run("MATCH (n) WHERE elementId(n) = $id SET n.locations = $new_locs", id=node_id, new_locs=new_locs_str)
                        node_downgraded += 1
                except Exception as e:
                    print(f"解析节点 JSON 失败: {e}")

        print(f" [Neo4j] 精准清理完成 '{keyword}':")
        print(f"   - 节点: 彻底删除 {node_deleted} 个, 安全解绑 {node_downgraded} 个")
        print(f"   - 关系: 彻底删除 {rel_deleted} 条, 安全解绑 {rel_downgraded} 条")


    def clean_neo4j_all(self):
        """清空 Neo4j 所有数据"""
        query = "MATCH (n) DETACH DELETE n"
        with self.driver.session() as session:
            result = session.run(query)
            summary = result.consume()
            print(f" [Neo4j] 全库已清空! 删除节点: {summary.counters.nodes_deleted}, 关系: {summary.counters.relationships_deleted}")

    def clean_es_by_keyword(self, keyword):
        """删除 ES 中 source_files 包含特定关键字的文档"""
        if not self.es.indices.exists(index=ES_INDEX):
            print(f" [ES] 索引 {ES_INDEX} 不存在，跳过。")
            return

        # 修复了这里的字段名，必须带 s！
        query = {
            "query": {
                "wildcard": {
                    "source_files": f"*{keyword}*" 
                }
            }
        }
        resp = self.es.delete_by_query(index=ES_INDEX, body=query)
        print(f" [ES] 已删除包含 '{keyword}' 的向量数据: {resp.get('deleted')} 条")

    def clean_es_all(self):
        """删除整个 ES 索引"""
        if self.es.indices.exists(index=ES_INDEX):
            self.es.indices.delete(index=ES_INDEX)
            print(f" [ES] 索引 {ES_INDEX} 已完全删除。")
        else:
            print(f" [ES] 索引 {ES_INDEX} 不存在。")

def main():
    parser = argparse.ArgumentParser(description="数据清理工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--keyword", "-k", help="要删除的文件名关键字 (例如: test_engine)")
    group.add_argument("--all", "-a", action="store_true", help=" 危险: 删除所有数据 (Neo4j + ES)")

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