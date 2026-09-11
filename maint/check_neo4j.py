"""
neo4j_inspect.py
查询 Neo4j 中所有实体节点和关系，输出到终端并保存为 JSON 文件

用法：
    python neo4j_inspect.py

依赖：
    pip install neo4j
"""

import json
import os
from datetime import datetime
from neo4j import GraphDatabase

# ── 配置区 ────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7688"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "ist081016")
# ─────────────────────────────────────────────────────────


def query_nodes(session) -> list[dict]:
    result = session.run("""
        MATCH (n:实体)
        RETURN
            n.name        AS name,
            n.entity_type AS entity_type,
            n.source_doc  AS source_doc,
            n.chunk_id    AS chunk_id
        ORDER BY n.entity_type, n.name
    """)
    return [dict(r) for r in result]


def query_relations(session) -> list[dict]:
    result = session.run("""
        MATCH (h:实体)-[r:RELATION]->(t:实体)
        RETURN
            h.name          AS head,
            h.entity_type   AS head_type,
            r.`type`        AS relation_type,
            r.subType       AS sub_type,
            r.fullType      AS full_type,
            t.name          AS tail,
            t.entity_type   AS tail_type,
            r.source_files  AS source_files,
            r.locations     AS locations
        ORDER BY r.`type`, h.name
    """)
    return [dict(r) for r in result]


def query_stats(session) -> dict:
    node_count = session.run(
        "MATCH (n:实体) RETURN count(n) AS cnt"
    ).single()["cnt"]

    rel_count = session.run(
        "MATCH (:实体)-[r:RELATION]->(:实体) RETURN count(r) AS cnt"
    ).single()["cnt"]

    type_dist = session.run("""
        MATCH (n:实体)
        RETURN n.entity_type AS entity_type, count(n) AS cnt
        ORDER BY cnt DESC
    """)

    rel_dist = session.run("""
        MATCH (:实体)-[r:RELATION]->(:实体)
        RETURN r.`type` AS relation_type, count(r) AS cnt
        ORDER BY cnt DESC
    """)

    return {
        "node_count": node_count,
        "relation_count": rel_count,
        "node_type_distribution": [dict(r) for r in type_dist],
        "relation_type_distribution": [dict(r) for r in rel_dist],
    }


def print_stats(stats: dict):
    print("=" * 60)
    print(f"  节点总数：{stats['node_count']}")
    print(f"  关系总数：{stats['relation_count']}")
    print()
    print("  节点类型分布：")
    for row in stats["node_type_distribution"]:
        print(f"    {row['entity_type']:<20} {row['cnt']} 条")
    print()
    print("  关系类型分布：")
    for row in stats["relation_type_distribution"]:
        print(f"    {row['relation_type']:<20} {row['cnt']} 条")
    print("=" * 60)


def print_nodes(nodes: list[dict]):
    print(f"\n{'─'*60}")
    print(f"  实体节点（共 {len(nodes)} 个）")
    print(f"{'─'*60}")
    cur_type = None
    for n in nodes:
        if n["entity_type"] != cur_type:
            cur_type = n["entity_type"]
            print(f"\n  【{cur_type}】")
        src = f"  [{n['source_doc']}]" if n.get("source_doc") else ""
        print(f"    · {n['name']}{src}")


def print_relations(relations: list[dict]):
    print(f"\n{'─'*60}")
    print(f"  关系（共 {len(relations)} 条）")
    print(f"{'─'*60}")
    cur_type = None
    for r in relations:
        if r["relation_type"] != cur_type:
            cur_type = r["relation_type"]
            print(f"\n  【{cur_type}】")
        sub = f"({r['sub_type']})" if r.get("sub_type") else ""
        print(f"    {r['head']}({r['head_type']})  --[{r['relation_type']}{sub}]-->  {r['tail']}({r['tail_type']})")


def main():
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        print(f"连接 Neo4j：{NEO4J_URI}")
        with driver.session() as session:
            stats     = query_stats(session)
            nodes     = query_nodes(session)
            relations = query_relations(session)

    # ── 打印到终端 ────────────────────────────────────────
    print_stats(stats)
    print_nodes(nodes)
    print_relations(relations)

    # ── 保存为 JSON ───────────────────────────────────────
    output = {
        "generated_at": datetime.now().isoformat(),
        "stats":        stats,
        "nodes":        nodes,
        "relations":    relations,
    }
    filename = f"neo4j_dump_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至：{filename}")


if __name__ == "__main__":
    main()