"""
step1_generate_vectors.py —— 文本向量化模块

职责：
    读取文本块（chunks JSON），为每个 chunk 的 content 字段生成语义向量，
    将向量矩阵和对应元数据分别保存到本地文件，供 step2_import_es.py 写入 ES。

输入（process_and_save）：
    input_file  (str) : chunk_doc 生成的 chunks JSON 文件路径
                        格式：list[dict]，每项至少包含：
                        {"id": int, "content": str, "source_file": str, "section_path": str}
    output_dir  (str) : 向量文件输出目录（不存在则自动创建）
    source_file (str) : 原始文档文件名（覆盖 chunk 中的 source_file 字段，用于统一来源标识）

输出（写入 output_dir）：
    chunks_embeddings.npy  : float32 numpy 数组，shape=(N, embedding_dim)
                             每行对应一个 chunk 的语义向量
    chunks_metadata.json   : 元数据文件，格式：
    {
        "global_ids"    : list[str],  # 每个 chunk 的全局唯一 MD5 哈希 ID
        "chunk_ids"     : list[str],  # 原始 chunk 序号（字符串形式）
        "source_files"  : list[str],  # 来源文档文件名列表
        "section_paths" : list[str],  # 层级路径列表
        "contents"      : list[str],  # 文本块内容列表
        "embedding_dim" : int,        # 向量维度
        "model_type"    : str         # 向量模型类型（local/ollama/openai_api）
    }
    两个文件的列表顺序严格对应（第 i 个向量对应第 i 条元数据）。

向量模型后端（由 maint_config.json 中 embedding.type 控制）：
    ┌─────────────┬────────────────────────────────────────────────────────┐
    │ type        │ 说明                                                   │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ local       │ 加载本地 HuggingFace sentence-transformers 模型，      │
    │             │ 批量计算（mean pooling + L2 归一化），适合离线环境     │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ ollama      │ 调用本机 Ollama /api/embeddings 接口，逐条调用         │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ openai_api  │ 调用 OpenAI 兼容 /v1/embeddings 接口，原生批量输入     │
    │             │ 兼容 OpenAI / DeepSeek / Moonshot 等                   │
    └─────────────┴────────────────────────────────────────────────────────┘

全局唯一 ID 生成规则：
    MD5(source_file + "_" + content + "_" + original_id)
    用于 ES 中的文档去重（相同内容不同文档产生不同 ID）。

二次开发提示：
    - 切换向量模型：修改 maint_config.json 中的 embedding.type
    - 调整批处理大小：修改 embedding.<type>.batch_size 配置项
    - 新增向量后端：添加对应 get_xxx_embedding 函数，并在主循环中注册
"""

import json
import numpy as np
import os
import hashlib
import requests
import time
from config_loader import SETTINGS

# ================= 配置读取 =================
EMBED_CONF = SETTINGS["embedding"]
# 向量模型类型：local / ollama / openai_api
EMBED_TYPE = EMBED_CONF.get("type", "local")
# ==============================================


def load_chunks(file_path):
    """
    读取 chunks JSON 文件。

    参数：
        file_path (str) : chunks JSON 文件路径

    返回：
        list[dict] : chunk 列表
    """
    print(f"正在读取文件: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_unique_id(content, chunk_name, original_id):
    """
    生成 chunk 的全局唯一 ID（MD5 哈希）。
    用于 Elasticsearch 文档 _id，保证同内容不同来源产生不同 ID，
    同时保证同来源同内容的 chunk 在多次导入时 ID 幂等（避免 ES 重复写入）。

    参数：
        content     (str)     : chunk 文本内容
        chunk_name  (str)     : 来源文档名（含扩展名）
        original_id (int/str) : chunk 在原文档中的序号

    返回：
        str : 32 位十六进制 MD5 字符串
    """
    raw_str = f"{chunk_name}_{content}_{original_id}"
    return hashlib.md5(raw_str.encode('utf-8')).hexdigest()


# ================= Ollama 调用逻辑 =================

def get_ollama_embedding(text, base_url, model_name):
    """
    调用 Ollama /api/embeddings 接口获取单条文本的向量（逐条调用）。

    配置来源：maint_config.json -> embedding.ollama
        base_url   (str) : Ollama 服务地址，如 "http://localhost:11434"
        model_name (str) : 已拉取的 Embedding 模型名称，如 "bge-m3:latest"

    参数：
        text       (str) : 待向量化的文本
        base_url   (str) : Ollama 服务地址
        model_name (str) : 模型名称

    返回：
        list[float] | None : 向量列表；调用失败时返回 None
    """
    if not base_url.endswith("/api/embeddings"):
        api_url = f"{base_url.rstrip('/')}/api/embeddings"
    else:
        api_url = base_url

    try:
        payload = {"model": model_name, "prompt": text}
        response = requests.post(api_url, json=payload, timeout=30)
        if response.status_code == 200:
            return response.json().get("embedding")
        else:
            print(f"Ollama Error: {response.text}")
            return None
    except Exception as e:
        print(f"Request Error: {e}")
        return None


# ================= Local (HuggingFace) 逻辑 =================

def get_local_embeddings_batch(texts, tokenizer, model, device):
    """
    使用本地 HuggingFace sentence-transformers 模型批量计算向量。
    采用 mean pooling + L2 归一化，与 sentence-transformers 库效果一致。

    配置来源：maint_config.json -> embedding.local
        model_path (str) : 模型目录路径
        device     (str) : 推理设备（"cuda" / "cpu"）
        batch_size (int) : 批处理大小

    参数：
        texts     (list[str]) : 待向量化的文本列表（一个批次）
        tokenizer             : HuggingFace tokenizer 实例
        model                 : HuggingFace model 实例
        device                : torch.device 实例

    返回：
        numpy.ndarray : shape=(len(texts), embedding_dim) 的 float32 数组
    """
    import torch

    def mean_pooling(model_output, attention_mask):
        """对 token 向量做注意力掩码加权平均，得到句子级向量。"""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    encoded_input = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
    with torch.no_grad():
        model_output = model(**encoded_input)

    sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    # L2 归一化，使余弦相似度等价于点积，便于后续检索
    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings.cpu().numpy()


# ================= 远程 OpenAI 兼容 Embedding API =================

def get_openai_api_embeddings_batch(texts, base_url, api_key, model_name, timeout):
    """
    调用远程 OpenAI 兼容 /v1/embeddings 接口批量生成向量。
    OpenAI 接口原生支持批量 input（字符串列表），一次请求返回所有结果。

    配置来源：maint_config.json -> embedding.openai_api
        base_url   (str) : API 基础地址，如 "https://api.openai.com/v1"
        api_key    (str) : 鉴权密钥
        model_name (str) : 模型名称，如 "text-embedding-3-small"
        timeout    (int) : 请求超时秒数
        batch_size (int) : 单次请求的文本条数上限

    参数：
        texts      (list[str]) : 待向量化的文本列表（一个批次）
        base_url   (str)       : API 基础地址
        api_key    (str)       : 鉴权密钥
        model_name (str)       : 模型名称
        timeout    (int)       : 请求超时秒数

    返回：
        numpy.ndarray | None : shape=(len(texts), embedding_dim) 的 float32 数组；
                               调用失败时返回 None
    """
    api_url = f"{base_url.rstrip('/')}/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    payload = {
        "model": model_name,
        "input": texts  # OpenAI 接口直接支持字符串列表
    }

    try:
        resp = requests.post(api_url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            # 按 index 排序，确保输出顺序与输入严格一致
            data_sorted = sorted(data, key=lambda x: x["index"])
            return np.array([item["embedding"] for item in data_sorted], dtype="float32")
        else:
            print(f"Remote Embedding API 响应异常 [{resp.status_code}]: {resp.text}")
            return None
    except Exception as e:
        print(f"Remote Embedding API 调用异常: {e}")
        return None


# ================= 主流程 =================

def process_and_save(input_file, output_dir, source_file=None):
    """
    完整向量化流程：读取 chunks → 初始化模型 → 批量生成向量 → 保存结果。
    由 pipeline_manager.py 的 Step 7 调用。

    输入：
        input_file  (str) : chunks JSON 文件路径（chunk_doc 输出）
        output_dir  (str) : 输出目录（自动创建）
        source_file (str) : 原始文档文件名，用于覆盖 chunk 中的 source_file 字段

    输出（output_dir 下）：
        chunks_embeddings.npy  : float32 向量矩阵，shape=(N, embedding_dim)
        chunks_metadata.json   : 元数据 JSON 文件（与向量严格对应）
    """
    local_tokenizer = None
    local_model = None
    device = None

    print(f"当前向量模型模式: [{EMBED_TYPE.upper()}]")

    # ── 初始化各模式的模型/连接资源 ──────────────────────────────
    if EMBED_TYPE == "local":
        import torch
        from transformers import AutoTokenizer, AutoModel

        conf = EMBED_CONF["local"]
        model_path = conf["model_path"]
        device_str = conf.get("device", "cuda")
        device = torch.device(device_str if torch.cuda.is_available() else "cpu")

        print(f"正在加载本地模型: {model_path} (Device: {device})")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型路径: {model_path}")

        local_tokenizer = AutoTokenizer.from_pretrained(model_path)
        local_model = AutoModel.from_pretrained(model_path)
        local_model.to(device)
        local_model.eval()
        batch_size = conf.get("batch_size", 32)

    elif EMBED_TYPE == "ollama":
        conf = EMBED_CONF["ollama"]
        print(f"Ollama 接口: {conf['base_url']}")
        print(f"Ollama 模型: {conf['model_name']}")
        batch_size = 10  # Ollama 为逐条调用，批次仅用于进度控制

    elif EMBED_TYPE == "openai_api":
        conf = EMBED_CONF.get("openai_api")
        if not conf:
            raise ValueError("配置文件中未找到 embedding.openai_api 配置块")
        print(f"Remote Embedding API: {conf['base_url']}")
        print(f"Remote Embedding 模型: {conf['model_name']}")
        batch_size = conf.get("batch_size", 64)

    else:
        raise ValueError(f"未知的 Embedding 类型: {EMBED_TYPE}")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # ── 加载 chunks 并准备元数据列表 ──────────────────────────────
    chunks = load_chunks(input_file)
    print(f"数据加载完成，共 {len(chunks)} 条")

    contents = []       # 文本内容列表（与向量一一对应）
    global_ids = []     # 全局唯一 MD5 ID 列表
    original_ids = []   # 原始 chunk 序号（字符串）
    source_files = []   # 来源文档文件名列表
    section_paths = []  # 层级路径列表

    for i, item in enumerate(chunks):
        content = item.get("content", "")
        # source_file 参数优先，回退到 chunk 自带的 source_file 字段
        s_file = source_file if source_file else item.get("source_file", "unknown")
        orig_id = item.get("id", i)
        s_path = item.get("section_path", "")

        unique_id = generate_unique_id(content, s_file, orig_id)

        contents.append(content)
        source_files.append(s_file)
        global_ids.append(unique_id)
        original_ids.append(str(orig_id))
        section_paths.append(s_path)

    # ── 批量向量化主循环 ──────────────────────────────────────────
    all_embeddings = []
    total = len(contents)
    start_time = time.time()

    print("开始计算向量...")

    for i in range(0, total, batch_size):
        batch_texts = contents[i: i + batch_size]

        if EMBED_TYPE == "local":
            embeddings = get_local_embeddings_batch(batch_texts, local_tokenizer, local_model, device)
            all_embeddings.append(embeddings)

        elif EMBED_TYPE == "ollama":
            # Ollama 为逐条调用，在 batch 内串行处理
            batch_result = []
            for text in batch_texts:
                vec = get_ollama_embedding(text, conf["base_url"], conf["model_name"])
                if vec:
                    batch_result.append(vec)
                else:
                    raise RuntimeError("Ollama Embedding 调用失败，请检查服务连接")
            all_embeddings.append(np.array(batch_result))

        elif EMBED_TYPE == "openai_api":
            # openai_api 原生支持批量输入
            embeddings = get_openai_api_embeddings_batch(
                batch_texts,
                base_url=conf["base_url"],
                api_key=conf["api_key"],
                model_name=conf["model_name"],
                timeout=conf.get("timeout", 60)
            )
            if embeddings is None:
                raise RuntimeError("Remote Embedding API 调用失败，请检查配置或网络")
            all_embeddings.append(embeddings)

        # 每处理 2 个批次打印一次进度
        if (i // batch_size) % 2 == 0:
            print(f"   进度: {min(i + batch_size, total)}/{total} ...")

    # ── 合并向量矩阵并保存结果 ────────────────────────────────────
    if not all_embeddings:
        print("未生成任何向量")
        return

    try:
        # 将所有 batch 的向量垂直堆叠为完整矩阵
        final_embeddings = np.vstack(all_embeddings).astype('float32')
    except ValueError as e:
        print(f"向量维度不一致或数据为空: {e}")
        return

    dims = final_embeddings.shape[1]

    # 保存向量矩阵（.npy 格式，供 step2 直接 np.load 读取）
    np.save(os.path.join(output_dir, "chunks_embeddings.npy"), final_embeddings)

    # 保存元数据（与向量严格对应，step2 按相同索引读取）
    meta_data = {
        "global_ids":    global_ids,
        "chunk_ids":     original_ids,
        "source_files":  source_files,
        "section_paths": section_paths,
        "contents":      contents,
        "embedding_dim": dims,
        "model_type":    EMBED_TYPE
    }
    with open(os.path.join(output_dir, "chunks_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta_data, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_time
    print(f"处理完成！耗时: {elapsed:.2f}s")
    print(f"向量维度: {dims} (已保存至 {output_dir})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="chunks json文件路径")
    parser.add_argument("--output-dir", required=True, help="向量保存目录")
    args = parser.parse_args()

    process_and_save(args.input, args.output_dir)
