"""
step2_import_es.py —— Elasticsearch 向量导入模块

职责：
    读取 step1_generate_vectors 生成的向量文件和元数据文件，
    以增量追加模式批量写入 Elasticsearch，构建向量检索索引。

输入（import_data）：
    data_dir (str) : step1_generate_vectors 的输出目录，须包含：
                     - chunks_embeddings.npy  : float32 向量矩阵
                     - chunks_metadata.json   : 元数据 JSON 文件

输出（写入 Elasticsearch）：
    索引名称由 maint_config.json -> elasticsearch.index_name 指定。
    每条文档字段：
        global_id    (keyword) : MD5 全局唯一 ID（同时作为 ES 文档 _id，防止重复写入）
        chunk_id     (keyword) : 原始 chunk 序号（字符串）
        text         (text)    : chunk 文本内容（支持全文检索）
        source_files (keyword) : 来源文档文件名
        section_path (keyword) : 层级路径
        embedding    (dense_vector) : 语义向量，dims 由实际向量维度决定，
                                      similarity="cosine"（余弦相似度）

增量策略：
    - 索引已存在：追加写入，不删除原有数据（幂等写入，同 global_id 的文档自动覆盖）
    - 索引不存在：自动创建并定义 Mapping

批量写入：
    每 500 条文档调用一次 elasticsearch.helpers.bulk，平衡写入速度和内存占用。

二次开发提示：
    - 修改索引名：调整 maint_config.json -> elasticsearch.index_name
    - 修改字段 Mapping：调整 create_index_if_not_exists 中的 mapping 字典
    - 修改批量大小：调整 import_data 中的 `if len(actions) >= 500` 阈值
    - 连接配置：修改 maint_config.json 中的 elasticsearch 配置块
"""

import numpy as np
import json
import time
import os
from elasticsearch import Elasticsearch, helpers
from config_loader import SETTINGS

# ================= 配置读取 =================
es_conf = SETTINGS["elasticsearch"]
ES_HOSTS = es_conf["hosts"]          # ES 节点地址列表，如 ["http://127.0.0.1:9201"]
ES_USER = es_conf["user"]            # ES 用户名
ES_PASS = es_conf["password"]        # ES 密码
ES_INDEX = es_conf["index_name"]     # 目标索引名称

# 临时清除代理环境变量，防止本地 ES 连接被代理拦截
for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(k, None)
# ===========================================

print(f"正在连接 ES: {ES_HOSTS} ...")
# 初始化 ES 客户端（模块级别，模块导入时即建立连接）
es = Elasticsearch(
    ES_HOSTS,
    basic_auth=(ES_USER, ES_PASS),
    request_timeout=30
)


def create_index_if_not_exists(dims):
    """
    若目标索引不存在则创建并定义 Mapping；若已存在则跳过（增量追加模式）。

    索引 Mapping 字段说明：
        global_id    : keyword，ES 文档 _id，用于幂等写入去重
        chunk_id     : keyword，原始 chunk 序号
        text         : text，全文检索字段
        source_files : keyword，来源文档文件名
        section_path : keyword，层级路径（如 "第一章/1.1/安装"）
        embedding    : dense_vector，语义向量，dims 由实际向量维度决定

    参数：
        dims (int) : 向量维度（由 chunks_embeddings.npy 的 shape[1] 决定）
    """
    if es.indices.exists(index=ES_INDEX):
        print(f"索引 {ES_INDEX} 已存在，准备追加数据...")
        return  # 索引已存在，跳过创建，直接追加

    mapping = {
        "mappings": {
            "properties": {
                "global_id":    {"type": "keyword"},
                "chunk_id":     {"type": "keyword"},
                "text":         {"type": "text"},
                "source_files": {"type": "keyword"},
                "section_path": {"type": "keyword"},
                "embedding": {
                    "type":       "dense_vector",
                    "dims":       dims,
                    "index":      True,
                    "similarity": "cosine"  # 余弦相似度，适合语义检索
                }
            }
        }
    }
    es.indices.create(index=ES_INDEX, body=mapping)
    print(f"索引 {ES_INDEX} 创建成功！(维度: {dims})")


def import_data(data_dir):
    """
    读取向量和元数据文件，批量写入 Elasticsearch。
    由 pipeline_manager.py 的 Step 8 调用。

    输入：
        data_dir (str) : step1_generate_vectors 的输出目录
                         必须包含 chunks_embeddings.npy 和 chunks_metadata.json

    处理流程：
        1. 加载向量矩阵（.npy）和元数据（.json）
        2. 若索引不存在则创建（自动推断向量维度）
        3. 构造 ES 文档列表，每 500 条批量写入一次
        4. 以 global_id 作为 ES 文档 _id，保证幂等（重复导入不产生重复文档）

    说明：
        - 向量和元数据按相同索引顺序读取（第 i 条向量对应第 i 条元数据）
        - 依赖调用方（pipeline_manager）提前调用 es.ping() 确认连接可用
    """
    VECTOR_FILE = os.path.join(data_dir, "chunks_embeddings.npy")
    META_FILE = os.path.join(data_dir, "chunks_metadata.json")

    if not os.path.exists(VECTOR_FILE) or not os.path.exists(META_FILE):
        print(f"错误：找不到数据文件！请先运行 Step 1。\n检查路径: {data_dir}")
        return

    try:
        # 加载向量矩阵和元数据
        vectors = np.load(VECTOR_FILE)
        dims = vectors.shape[1]

        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)

        global_ids   = meta["global_ids"]
        orig_ids     = meta["chunk_ids"]
        text_list    = meta["contents"]
        name_list    = meta["source_files"]
        path_list    = meta["section_paths"]

        count = len(vectors)
        print(f"读入 {count} 条数据，准备写入...")

        # 若索引不存在则创建
        create_index_if_not_exists(dims)

        actions = []
        start_time = time.time()

        for i, (vec, text, name, gid, oid, s_path) in enumerate(
                zip(vectors, text_list, name_list, global_ids, orig_ids, path_list)):
            doc = {
                "_index": ES_INDEX,
                "_id": gid,          # 以 global_id 作为文档 _id，保证幂等写入
                "_source": {
                    "global_id":    gid,
                    "chunk_id":     oid,
                    "text":         text,
                    "source_files": name,
                    "section_path": s_path,
                    "embedding":    vec.tolist()  # numpy float32 转 Python list
                }
            }
            actions.append(doc)

            # 每积累 500 条文档执行一次批量写入，平衡速度与内存
            if len(actions) >= 500:
                helpers.bulk(es, actions)
                actions = []
                print(f"   已写入 {i + 1}/{count} ...")

        # 写入剩余不足 500 条的文档
        if actions:
            helpers.bulk(es, actions)

        print(f"全部导入完成！耗时: {time.time() - start_time:.2f} 秒")
        print(f"提示：图谱联动查询时，请使用 chunk_id + filename 进行匹配。")

    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="包含向量数据的目录")
    args = parser.parse_args()

    if es.ping():
        import_data(args.data_dir)
    else:
        print("无法连接到 ES，请检查 Docker。")
