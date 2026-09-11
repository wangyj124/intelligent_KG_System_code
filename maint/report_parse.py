"""
检修报告解析 + 向量入库工具
============================
功能：
  1. 读取一个或多个 .docx 检修报告，解析表格，输出 CSV
  2. 将每条记录构造为结构化 chunk，用本地 Embedding 模型编码后写入 Elasticsearch

依赖安装：
  pip install python-docx sentence-transformers elasticsearch

配置说明（见脚本底部 CONFIG 字典）：
  - embedding.model_path : 本地 sentence-transformers 模型路径
  - embedding.device     : "cuda" 或 "cpu"
  - elasticsearch.*      : ES 连接信息

用法：
  # 只解析，输出 CSV（不写 ES）
  python parse_maintenance_reports.py ./检修报告/

  # 解析 + 写入 ES
  python parse_maintenance_reports.py ./检修报告/ --ingest

  # 只写入 ES（跳过解析，读取已有 CSV）
  python parse_maintenance_reports.py --ingest-only maintenance_reports.csv
"""

import sys
import re
import csv
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

# ──────────────────────────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────────────────────────
CONFIG = {
    "embedding": {
        "model_path": "/home/yanhan/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "device": "cuda",
        "batch_size": 32,
    },
    "elasticsearch": {
        "hosts": ["http://127.0.0.1:9201"],
        "user": "elastic",
        "password": "ist081016",
        "index_name": "maintenance_report_chunks",
    },
}

WNS   = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14NS = "http://schemas.microsoft.com/office/word/2010/wordml"

CSV_COLUMNS = [
    "文件名", "主题", "检修类型", "问题类型", "部套图号", "部套名称",
    "序号", "NBR_STARTS", "NBR_FAST_STARTS", "OH", "DYN_OH", "EOH",
    "问题描述", "请反馈", "答复",
]


# ══════════════════════════════════════════════════════════════════
# ① 文档解析模块
# ══════════════════════════════════════════════════════════════════

def get_cell_text(cell) -> str:
    return "\n".join(p.text for p in cell.paragraphs).strip()


def get_checked_items(cell) -> str:
    selected = []
    for para in cell.paragraphs:
        items = []
        for child in para._element:
            tag = child.tag.split("}")[-1]
            if tag == "r":
                t_elems = child.findall(f"{{{WNS}}}t")
                text = "".join(t.text or "" for t in t_elems).strip()
                if text:
                    items.append(("text", text))
            elif tag == "sdt":
                checked_elems = child.findall(f".//{{{W14NS}}}checked")
                val = "0"
                if checked_elems:
                    val = checked_elems[0].get(f"{{{W14NS}}}val", "0")
                items.append(("checkbox", val))
        i = 0
        while i < len(items):
            kind, value = items[i]
            if kind == "checkbox" and value == "1":
                if i + 1 < len(items) and items[i + 1][0] == "text":
                    selected.append(items[i + 1][1])
            i += 1
    return "、".join(selected) if selected else ""


def clean_field(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_description_feedback(raw: str):
    raw = re.sub(r"^问题描述[：:]\s*", "", raw, flags=re.DOTALL).strip()
    for pat in [r"\n请反馈[：:]", r"\n\s*请反馈[：:]"]:
        parts = re.split(pat, raw, maxsplit=1, flags=re.DOTALL)
        if len(parts) == 2:
            return clean_field(parts[0]), clean_field(parts[1])
    return clean_field(raw), ""


def extract_reply(raw: str) -> str:
    return clean_field(re.sub(r"^答复[：:]\s*", "", raw, flags=re.DOTALL))


def parse_report(docx_path: str) -> list:
    from docx import Document
    doc = Document(docx_path)
    filename = Path(docx_path).name

    if not doc.tables:
        print(f"  [警告] {filename} 未找到表格，跳过。")
        return []

    table = doc.tables[0]
    rows  = table.rows

    header = {"文件名": filename, "主题": "", "检修类型": "",
              "问题类型": "", "部套图号": "", "部套名称": ""}

    for row in rows:
        c0 = get_cell_text(row.cells[0])
        if   "主题"   in c0: header["主题"]     = get_cell_text(row.cells[1])
        elif "检修类型" in c0: header["检修类型"] = get_checked_items(row.cells[1])
        elif "问题类型" in c0: header["问题类型"] = get_checked_items(row.cells[1])
        elif "部套图号" in c0: header["部套图号"] = get_cell_text(row.cells[1])
        elif "部套名称" in c0: header["部套名称"] = get_cell_text(row.cells[1])

    body_start_indices = []
    for idx, row in enumerate(rows):
        c0 = get_cell_text(row.cells[0])
        c1 = get_cell_text(row.cells[1]) if len(row.cells) > 1 else ""
        if ("NBR STARTS" in c0 or "启动次数" in c0) and ("快速启次数" in c1 or "NBR FAST" in c1):
            body_start_indices.append(idx)

    if not body_start_indices:
        print(f"  [警告] {filename} 未找到可循环主体，跳过主体解析。")
        return [{**header, "序号": 1, "NBR_STARTS": "", "NBR_FAST_STARTS": "",
                 "OH": "", "DYN_OH": "", "EOH": "", "问题描述": "", "请反馈": "", "答复": ""}]

    records = []
    for seq, start_idx in enumerate(body_start_indices, start=1):
        body = {"序号": seq, "NBR_STARTS": "", "NBR_FAST_STARTS": "",
                "OH": "", "DYN_OH": "", "EOH": "", "问题描述": "", "请反馈": "", "答复": ""}
        end_idx = body_start_indices[seq] if seq < len(body_start_indices) else len(rows)

        i = start_idx
        while i < end_idx:
            row = rows[i]
            c0  = get_cell_text(row.cells[0])
            if i == start_idx + 1 and len(row.cells) >= 5:
                body["NBR_STARTS"]      = get_cell_text(row.cells[0])
                body["NBR_FAST_STARTS"] = get_cell_text(row.cells[1])
                body["OH"]              = get_cell_text(row.cells[2])
                body["DYN_OH"]          = get_cell_text(row.cells[3])
                body["EOH"]             = get_cell_text(row.cells[4])
            elif c0.startswith("问题描述") or "问题描述" in c0[:10]:
                body["问题描述"], body["请反馈"] = split_description_feedback(c0)
            elif c0.startswith("答复") and "实施" not in c0[:6]:
                body["答复"] = extract_reply(c0)
            i += 1

        records.append({**header, **body})
    return records


def collect_docx_files(paths: list) -> list:
    result = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            for f in sorted(path.rglob("*.docx")):
                if not f.name.startswith("~$"):
                    result.append(str(f))
        elif path.is_file() and path.suffix.lower() == ".docx" and not path.name.startswith("~$"):
            result.append(str(path))
        else:
            print(f"[警告] 路径不存在或不是 .docx 文件，已跳过：{p}")
    return result


# ══════════════════════════════════════════════════════════════════
# ② Chunk 构造模块
# ══════════════════════════════════════════════════════════════════

def build_chunk_text(row: dict) -> str:
    """
    将一条记录构造为面向语义检索的自然语言 chunk。

    设计原则：
      - 所有关键字段都以「标签: 值」的形式出现，保证关键词可被检索到
      - 问题描述和答复是语义核心，放在最显著位置
      - 运行数据作为上下文辅助，支持"运行了多久出现该问题"类查询
    """
    lines = []

    # —— 元数据头部 ——
    lines.append(f"【报告编号】{Path(row['文件名']).stem}")
    lines.append(f"【主题】{row['主题']}")
    lines.append(f"【检修类型】{row.get('检修类型') or '未填写'}")
    lines.append(f"【问题类型】{row.get('问题类型') or '未填写'}")
    lines.append(f"【部套图号】{row['部套图号']}")
    lines.append(f"【部套名称】{row['部套名称']}")

    # —— 运行状态 ——
    run_parts = []
    if row.get("EOH"):            run_parts.append(f"等效运行小时数(EOH): {row['EOH']}h")
    if row.get("OH"):             run_parts.append(f"运行小时数(OH): {row['OH']}h")
    if row.get("DYN_OH"):         run_parts.append(f"动态小时数(DYN OH): {row['DYN_OH']}h")
    if row.get("NBR_STARTS"):     run_parts.append(f"启动次数: {row['NBR_STARTS']}次")
    if row.get("NBR_FAST_STARTS"):run_parts.append(f"快速启动次数: {row['NBR_FAST_STARTS']}次")
    if run_parts:
        lines.append("【运行状态】" + "，".join(run_parts))

    # —— 语义核心 ——
    if row.get("问题描述"):
        lines.append(f"\n【故障描述】\n{row['问题描述']}")
    if row.get("请反馈"):
        lines.append(f"\n【现场请求反馈】\n{row['请反馈']}")
    if row.get("答复"):
        lines.append(f"\n【专家答复 / 处置措施】\n{row['答复']}")

    return "\n".join(lines)


def make_doc_id(row: dict) -> str:
    """生成稳定的文档 ID，保证同一记录重复导入不重复写入。"""
    key = f"{row['文件名']}::{row['序号']}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def record_to_es_doc(row: dict, vector: list) -> dict:
    """将一条记录 + 向量组装为 ES 文档。"""
    def safe_int(v):
        try:
            return int(str(v).replace(",", "").strip())
        except (ValueError, TypeError):
            return None

    return {
        # 全文检索字段
        "chunk_text": build_chunk_text(row),
        "问题描述":    row.get("问题描述", ""),
        "答复":       row.get("答复", ""),
        "请反馈":      row.get("请反馈", ""),
        # 过滤/聚合字段
        "文件名":      row["文件名"],
        "报告编号":    Path(row["文件名"]).stem,
        "主题":        row["主题"],
        "检修类型":    row.get("检修类型", ""),
        "问题类型":    row.get("问题类型", ""),
        "部套图号":    row["部套图号"],
        "部套名称":    row["部套名称"],
        "序号":        int(row["序号"]) if str(row["序号"]).isdigit() else row["序号"],
        # 数值字段
        "NBR_STARTS":      safe_int(row.get("NBR_STARTS")),
        "NBR_FAST_STARTS": safe_int(row.get("NBR_FAST_STARTS")),
        "OH":              safe_int(row.get("OH")),
        "DYN_OH":          safe_int(row.get("DYN_OH")),
        "EOH":             safe_int(row.get("EOH")),
        # 向量
        "embedding": vector,
        # 时间戳
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }


# ══════════════════════════════════════════════════════════════════
# ③ Embedding 模块
# ══════════════════════════════════════════════════════════════════

def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    cfg = CONFIG["embedding"]
    print(f"\n[Embedding] 加载模型：{cfg['model_path']}")
    print(f"[Embedding] device={cfg['device']}")
    model = SentenceTransformer(cfg["model_path"], device=cfg["device"])
    dim = model.get_sentence_embedding_dimension()
    print(f"[Embedding] 加载完成，向量维度：{dim}")
    return model


def encode_chunks(model, texts: list) -> list:
    cfg = CONFIG["embedding"]
    batch_size = cfg.get("batch_size", 32)
    print(f"[Embedding] 编码 {len(texts)} 条 chunk，batch_size={batch_size} ...")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return [v.tolist() for v in vectors]


# ══════════════════════════════════════════════════════════════════
# ④ Elasticsearch 模块
# ══════════════════════════════════════════════════════════════════

def get_es_client():
    from elasticsearch import Elasticsearch
    cfg = CONFIG["elasticsearch"]
    client = Elasticsearch(
        hosts=cfg["hosts"],
        basic_auth=(cfg["user"], cfg["password"]),
        verify_certs=False,
        ssl_show_warn=False,
        request_timeout=30,
    )
    info = client.info()
    print(f"[ES] 已连接：{cfg['hosts']}  版本={info['version']['number']}")
    return client


def build_es_index_mapping(vector_dim: int) -> dict:
    """
    索引 Mapping 设计：
      chunk_text / 问题描述 / 答复  → text（分词全文检索）
      检修类型 / 部套名称 等         → keyword（精确过滤/聚合）
      EOH / OH 等                    → integer（范围查询）
      embedding                      → dense_vector（kNN 向量检索）

    中文分析器优先使用 smartcn（需安装插件），否则自动降级为 standard。
    安装方式：bin/elasticsearch-plugin install analysis-smartcn
    """
    return {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "chinese_analyzer": {
                        "type": "custom",
                        "tokenizer": "smartcn_tokenizer",
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                # —— 全文检索 ——
                "chunk_text": {
                    "type": "text",
                    "analyzer": "chinese_analyzer",
                    "search_analyzer": "chinese_analyzer",
                    "fields": {"keyword": {"type": "keyword", "ignore_above": 512}}
                },
                "问题描述": {"type": "text", "analyzer": "chinese_analyzer"},
                "答复":     {"type": "text", "analyzer": "chinese_analyzer"},
                "请反馈":   {"type": "text", "analyzer": "chinese_analyzer"},
                # —— 精确过滤 ——
                "文件名":   {"type": "keyword"},
                "报告编号": {"type": "keyword"},
                "主题":     {"type": "keyword"},
                "检修类型": {"type": "keyword"},
                "问题类型": {"type": "keyword"},
                "部套图号": {"type": "keyword"},
                "部套名称": {"type": "keyword"},
                "序号":     {"type": "integer"},
                # —— 数值范围 ——
                "NBR_STARTS":      {"type": "integer"},
                "NBR_FAST_STARTS": {"type": "integer"},
                "OH":              {"type": "integer"},
                "DYN_OH":          {"type": "integer"},
                "EOH":             {"type": "integer"},
                # —— 向量 ——
                "embedding": {
                    "type": "dense_vector",
                    "dims": vector_dim,
                    "index": True,
                    "similarity": "cosine",
                },
                # —— 时间 ——
                "ingested_at": {"type": "date"},
            }
        }
    }


def ensure_index(client, index_name: str, vector_dim: int):
    """若索引不存在则创建；已存在则跳过（不清空数据）。"""
    if client.indices.exists(index=index_name):
        print(f"[ES] 索引 '{index_name}' 已存在，跳过创建。")
        return

    mapping = build_es_index_mapping(vector_dim)
    try:
        client.indices.create(index=index_name, body=mapping)
        print(f"[ES] 索引 '{index_name}' 创建成功（向量维度={vector_dim}）。")
    except Exception as e:
        # smartcn 插件未安装时，自动降级为 standard 分析器
        if "smartcn" in str(e).lower() or "Unknown tokenizer" in str(e):
            print(f"[ES] smartcn 插件未安装，降级为 standard 分析器...")
            mapping["settings"]["analysis"]["analyzer"]["chinese_analyzer"]["tokenizer"] = "standard"
            client.indices.create(index=index_name, body=mapping)
            print(f"[ES] 索引 '{index_name}' 创建成功（standard 分析器）。")
            print(f"[ES] 提示：安装 smartcn 插件可获得更好的中文分词效果：")
            print(f"[ES]   bin/elasticsearch-plugin install analysis-smartcn")
        else:
            raise


def bulk_ingest(client, index_name: str, es_docs: list, doc_ids: list):
    """批量写入 ES（index 操作 = upsert，相同 ID 会覆盖更新）。"""
    from elasticsearch.helpers import bulk

    actions = [
        {"_op_type": "index", "_index": index_name, "_id": doc_id, **doc}
        for doc, doc_id in zip(es_docs, doc_ids)
    ]

    success, errors = bulk(client, actions, raise_on_error=False, request_timeout=60)
    print(f"[ES] 写入完成：成功 {success} 条")
    if errors:
        print(f"[ES] 写入错误 {len(errors)} 条，首条错误：")
        print(json.dumps(errors[0], ensure_ascii=False, indent=2))
    return success, errors


# ══════════════════════════════════════════════════════════════════
# ⑤ 主流程
# ══════════════════════════════════════════════════════════════════

def parse_and_save_csv(input_paths: list, output_csv: str) -> list:
    docx_files = collect_docx_files(input_paths)
    if not docx_files:
        print("未找到任何 .docx 文件，请检查输入路径。")
        return []

    print(f"\n共找到 {len(docx_files)} 个检修报告文件，开始解析...\n")
    all_records = []
    for fp in docx_files:
        print(f"  解析：{Path(fp).name}")
        try:
            records = parse_report(fp)
            all_records.extend(records)
            print(f"    → 提取到 {len(records)} 条记录")
        except Exception as e:
            print(f"    [错误] 解析失败：{e}")

    if not all_records:
        print("未提取到任何记录。")
        return []

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nCSV 写入完成：{output_csv}（共 {len(all_records)} 条）")
    return all_records


def load_records_from_csv(csv_path: str) -> list:
    records = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(dict(row))
    print(f"[CSV] 从 {csv_path} 读取了 {len(records)} 条记录。")
    return records


def ingest_to_es(records: list):
    if not records:
        print("[ES] 无记录可写入，跳过。")
        return

    # 1. 构造 chunk 文本
    print(f"\n[Chunk] 构造 {len(records)} 条 chunk 文本...")
    chunk_texts = [build_chunk_text(r) for r in records]

    # 可选：打印第一条 chunk 供确认
    print("\n" + "─" * 60)
    print("【示例 Chunk（第1条）】")
    print(chunk_texts[0])
    print("─" * 60 + "\n")

    # 2. Embedding 编码
    model   = load_embedding_model()
    vectors = encode_chunks(model, chunk_texts)
    vector_dim = len(vectors[0])

    # 3. 连接 ES + 建索引
    client     = get_es_client()
    index_name = CONFIG["elasticsearch"]["index_name"]
    ensure_index(client, index_name, vector_dim)

    # 4. 组装 + 写入
    es_docs = [record_to_es_doc(r, v) for r, v in zip(records, vectors)]
    doc_ids = [make_doc_id(r) for r in records]
    bulk_ingest(client, index_name, es_docs, doc_ids)

    print(f"\n🎉 入库完成！")
    print(f"   索引名称 : {index_name}")
    print(f"   文档数量 : {len(es_docs)}")
    print(f"   向量维度 : {vector_dim}")
    print(f"\n   kNN 检索示例（Python）：")
    print("""
   from elasticsearch import Elasticsearch
   from sentence_transformers import SentenceTransformer

   model = SentenceTransformer("<model_path>")
   query_vec = model.encode("燃烧器嵌件裂纹如何处理", normalize_embeddings=True).tolist()

   es = Elasticsearch(["http://127.0.0.1:9201"], basic_auth=("elastic", "ist081016"))
   result = es.search(
       index="maintenance_report_chunks",
       body={
           "knn": {
               "field": "embedding",
               "query_vector": query_vec,
               "k": 5,
               "num_candidates": 50,
           },
           "_source": ["主题", "部套名称", "问题描述", "答复", "EOH"],
       }
   )
   for hit in result["hits"]["hits"]:
       print(hit["_score"], hit["_source"]["答复"])
    """)


def main():
    args = sys.argv[1:]

    # 模式一：--ingest-only  读取已有 CSV 直接写 ES
    if args and args[0] == "--ingest-only":
        if len(args) < 2:
            print("用法：python parse_maintenance_reports.py --ingest-only <csv文件>")
            sys.exit(1)
        records = load_records_from_csv(args[1])
        ingest_to_es(records)
        return

    # 模式二/三：解析 docx
    if not args:
        print(__doc__)
        sys.exit(1)

    do_ingest   = "--ingest" in args
    input_paths = [a for a in args if not a.startswith("--")]

    output_csv = "maintenance_reports.csv"
    records    = parse_and_save_csv(input_paths, output_csv)

    if do_ingest and records:
        print("\n" + "─" * 50)
        print("开始写入 Elasticsearch ...")
        print("─" * 50)
        ingest_to_es(records)
    elif not do_ingest:
        print("\n提示：如需同时写入 ES，请添加 --ingest 参数，例如：")
        print(f"  python parse_maintenance_reports.py {' '.join(input_paths)} --ingest")


if __name__ == "__main__":
    main()