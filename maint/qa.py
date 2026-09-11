"""
检修报告 QA 助手
================
基于 Elasticsearch 向量检索 + 本地 Ollama LLM 的问答系统。

检索策略：混合检索（Hybrid Search）
  - kNN 向量检索   → 语义相似（"陶瓷管裂了怎么处理" 能匹配到相关案例）
  - BM25 全文检索  → 关键词精确（部件编号、专业术语不会被语义漂移）
  - RRF 融合排序   → 两路结果互补，综合排名

LLM：Ollama（qwen2.5vl:32b，本地推理）
Embedding：本地 sentence-transformers（paraphrase-multilingual-MiniLM-L12-v2）

依赖安装：
  pip install sentence-transformers elasticsearch requests

用法：
  # 交互式对话（推荐）
  python qa_assistant.py

  # 单次问答（脚本调用）
  python qa_assistant.py --query "燃烧器嵌件裂纹超标应该怎么处理？"

  # 调试模式（打印检索到的 chunk）
  python qa_assistant.py --debug
"""

import sys
import json
import re
import textwrap
import argparse
import requests
from typing import Optional

# ──────────────────────────────────────────────────────────────────
# 配置（与 parse_maintenance_reports.py 保持一致）
# ──────────────────────────────────────────────────────────────────
CONFIG = {
    "embedding": {
        "model_path": "/home/yanhan/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "device": "cuda",
    },
    "llm": {
        "base_url": "http://localhost:11434",
        "model_name": "qwen2.5vl:32b",
        "temperature": 0.1,      # 问答场景建议低温，减少幻觉
        "num_ctx": 8192,         # 上下文窗口，可根据模型实际支持调整
        "timeout": 120,          # 请求超时（秒），大模型推理较慢
    },
    "elasticsearch": {
        "hosts": ["http://127.0.0.1:9201"],
        "user": "elastic",
        "password": "ist081016",
        "index_name": "maintenance_report_chunks",
    },
    "retrieval": {
        "top_k": 5,              # 最终返回的 chunk 数量
        "knn_candidates": 50,    # kNN 初选候选数（越大召回越全，越慢）
        "bm25_size": 10,         # BM25 初选数量
        "min_score": 0.0,        # 过滤掉相关性过低的结果（0.0 = 不过滤）
    },
}

# ──────────────────────────────────────────────────────────────────
# System Prompt（领域专属）
# ──────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """你是一名专业的燃气轮机检修技术助手，专门解答设备检修、故障处理相关问题。

你的回答依据来自真实的检修报告案例库，每条案例包含：故障描述、专家答复和处置措施。

回答规范：
1. 优先引用案例库中的具体案例和专家意见，而非泛泛而谈
2. 回答时注明案例的关键背景（检修类型、部套名称、运行小时数等），增强可信度
3. 如果案例库中有多个相关案例，归纳共同规律并指出差异
4. 如果案例库中没有直接相关的案例，明确说明"案例库中未找到直接相关记录"，再结合通用知识作答
5. 涉及安全操作的内容，提醒用户以现场实际情况和原厂手册为准
6. 回答语言简洁专业，避免重复堆砌原文

回答格式建议：
- 先给出核心结论/处置建议
- 再列出支撑案例（案例编号、故障描述摘要、专家建议）
- 最后补充注意事项（如有）
"""


# ══════════════════════════════════════════════════════════════════
# ① Embedding 模块（懒加载，首次检索时初始化）
# ══════════════════════════════════════════════════════════════════

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        cfg = CONFIG["embedding"]
        print(f"[Embedding] 加载模型中：{cfg['model_path']} ...")
        _embedding_model = SentenceTransformer(cfg["model_path"], device=cfg["device"])
        print(f"[Embedding] 加载完成，维度={_embedding_model.get_sentence_embedding_dimension()}")
    return _embedding_model


def embed_query(text: str) -> list:
    """将查询文本编码为向量。"""
    model = get_embedding_model()
    vec = model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
    return vec.tolist()


# ══════════════════════════════════════════════════════════════════
# ② Elasticsearch 检索模块
# ══════════════════════════════════════════════════════════════════

_es_client = None

def get_es_client():
    global _es_client
    if _es_client is None:
        from elasticsearch import Elasticsearch
        cfg = CONFIG["elasticsearch"]
        _es_client = Elasticsearch(
            hosts=cfg["hosts"],
            basic_auth=(cfg["user"], cfg["password"]),
            verify_certs=False,
            ssl_show_warn=False,
            request_timeout=30,
        )
    return _es_client


def hybrid_search(query: str, debug: bool = False) -> list:
    """
    混合检索：kNN 向量检索 + BM25 全文检索，通过 RRF 融合排序。

    ES 8.x 原生支持 RRF（Reciprocal Rank Fusion），无需手动合并。
    若 ES 版本 < 8.8（RRF 需白金许可），自动降级为纯 kNN 检索。
    """
    cfg_r = CONFIG["retrieval"]
    cfg_e = CONFIG["elasticsearch"]
    es    = get_es_client()
    index = cfg_e["index_name"]

    # 1. 对查询文本做向量编码
    query_vec = embed_query(query)

    # 2. 尝试 RRF 混合检索（ES 8.8+）
    try:
        body = {
            "size": cfg_r["top_k"],
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["chunk_text^2", "问题描述^2", "答复^1.5", "部套名称", "主题"],
                    "type": "best_fields",
                }
            },
            "knn": {
                "field": "embedding",
                "query_vector": query_vec,
                "k": cfg_r["top_k"],
                "num_candidates": cfg_r["knn_candidates"],
            },
            "rank": {
                "rrf": {
                    "window_size": cfg_r["bm25_size"],
                    "rank_constant": 60,
                }
            },
            "_source": [
                "chunk_text", "主题", "报告编号", "检修类型", "问题类型",
                "部套名称", "部套图号", "序号",
                "EOH", "OH", "NBR_STARTS",
                "问题描述", "请反馈", "答复",
            ],
        }
        resp = es.search(index=index, body=body)
        hits = resp["hits"]["hits"]
        if debug:
            print(f"\n[检索] 使用 RRF 混合检索，命中 {len(hits)} 条")
        return hits

    except Exception as e:
        err_str = str(e)
        # RRF 不支持时降级
        if "rrf" in err_str.lower() or "license" in err_str.lower() or "x_content_parse" in err_str.lower():
            if debug:
                print(f"[检索] RRF 不可用（{err_str[:80]}），降级为纯 kNN 检索")
            return knn_only_search(query_vec, query, debug)
        raise


def knn_only_search(query_vec: list, query_text: str, debug: bool = False) -> list:
    """
    降级检索：先 kNN 召回，再对结果做 BM25 重排序（手动两阶段）。
    适用于 ES < 8.8 或无白金许可的环境。
    """
    cfg_r = CONFIG["retrieval"]
    cfg_e = CONFIG["elasticsearch"]
    es    = get_es_client()
    index = cfg_e["index_name"]

    source_fields = [
        "chunk_text", "主题", "报告编号", "检修类型", "问题类型",
        "部套名称", "部套图号", "序号",
        "EOH", "OH", "NBR_STARTS",
        "问题描述", "请反馈", "答复",
    ]

    # 阶段一：kNN 召回候选集
    knn_body = {
        "size": cfg_r["knn_candidates"],
        "knn": {
            "field": "embedding",
            "query_vector": query_vec,
            "k": cfg_r["knn_candidates"],
            "num_candidates": cfg_r["knn_candidates"] * 2,
        },
        "_source": source_fields,
    }
    knn_resp = es.search(index=index, body=knn_body)
    knn_hits = knn_resp["hits"]["hits"]

    if not knn_hits:
        return []

    # 阶段二：在候选集 ID 上做 BM25 重排序
    candidate_ids = [h["_id"] for h in knn_hits]
    bm25_body = {
        "size": cfg_r["top_k"],
        "query": {
            "bool": {
                "must": {
                    "multi_match": {
                        "query": query_text,
                        "fields": ["chunk_text^2", "问题描述^2", "答复^1.5", "部套名称", "主题"],
                    }
                },
                "filter": {"ids": {"values": candidate_ids}},
            }
        },
        "_source": source_fields,
    }
    try:
        bm25_resp = es.search(index=index, body=bm25_body)
        bm25_hits = bm25_resp["hits"]["hits"]
        # 若 BM25 命中数不足，用 kNN 结果补齐
        bm25_ids = {h["_id"] for h in bm25_hits}
        for h in knn_hits:
            if len(bm25_hits) >= cfg_r["top_k"]:
                break
            if h["_id"] not in bm25_ids:
                bm25_hits.append(h)
        if debug:
            print(f"[检索] 两阶段检索，kNN召回={len(knn_hits)}，BM25重排={len(bm25_hits)}")
        return bm25_hits[:cfg_r["top_k"]]
    except Exception:
        # BM25 也失败，直接返回 kNN top-k
        return knn_hits[:cfg_r["top_k"]]


def format_retrieved_chunks(hits: list) -> tuple:
    """
    将检索结果格式化为：
      - context_text : 注入 Prompt 的上下文字符串
      - sources      : 用于显示给用户的溯源信息列表
    """
    context_parts = []
    sources = []

    for i, hit in enumerate(hits, start=1):
        src = hit["_source"]
        score = hit.get("_score", 0)

        # 构造注入 Prompt 的上下文块
        chunk_lines = [f"--- 案例 {i} ---"]
        chunk_lines.append(f"报告编号：{src.get('报告编号', '')}")
        chunk_lines.append(f"主题：{src.get('主题', '')}")
        chunk_lines.append(f"部套名称：{src.get('部套名称', '')}（图号：{src.get('部套图号', '')}）")
        chunk_lines.append(f"检修类型：{src.get('检修类型', '')}  问题类型：{src.get('问题类型', '')}")

        eoh = src.get("EOH")
        if eoh:
            chunk_lines.append(f"等效运行小时数(EOH)：{eoh}h")

        if src.get("问题描述"):
            chunk_lines.append(f"\n[故障描述]\n{src['问题描述']}")
        if src.get("请反馈"):
            chunk_lines.append(f"\n[现场反馈]\n{src['请反馈']}")
        if src.get("答复"):
            chunk_lines.append(f"\n[专家答复]\n{src['答复']}")

        context_parts.append("\n".join(chunk_lines))

        # 溯源信息
        sources.append({
            "序号": i,
            "报告编号": src.get("报告编号", ""),
            "主题": src.get("主题", ""),
            "部套名称": src.get("部套名称", ""),
            "EOH": src.get("EOH", ""),
            "相关度得分": round(score, 4),
        })

    context_text = "\n\n".join(context_parts)
    return context_text, sources


# ══════════════════════════════════════════════════════════════════
# ③ LLM 模块（Ollama HTTP API）
# ══════════════════════════════════════════════════════════════════

def build_prompt(query: str, context: str) -> str:
    """构造 RAG Prompt（将检索上下文注入用户问题前）。"""
    return f"""以下是从检修报告案例库中检索到的相关案例，请基于这些案例回答用户的问题。

========== 案例库检索结果 ==========
{context}
=====================================

用户问题：{query}

请根据上述案例给出专业、准确的回答："""


def stream_llm(prompt: str, history: list = None) -> str:
    """
    调用 Ollama /api/chat 接口（流式输出）。
    history 格式：[{"role": "user"/"assistant", "content": "..."}]
    """
    cfg = CONFIG["llm"]
    url = f"{cfg['base_url']}/api/chat"

    messages = []
    # 注入系统 Prompt
    messages.append({"role": "system", "content": SYSTEM_PROMPT})
    # 注入历史轮次（多轮对话）
    if history:
        messages.extend(history)
    # 当前问题（含检索上下文）
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model":   cfg["model_name"],
        "messages": messages,
        "stream":  True,
        "options": {
            "temperature": cfg["temperature"],
            "num_ctx":     cfg["num_ctx"],
        },
    }

    full_response = ""
    try:
        with requests.post(url, json=payload, stream=True, timeout=cfg["timeout"]) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue

                # Ollama /api/chat 的流式格式
                delta = data.get("message", {}).get("content", "")
                if delta:
                    print(delta, end="", flush=True)
                    full_response += delta

                if data.get("done", False):
                    break

    except requests.exceptions.ConnectionError:
        print(f"\n[错误] 无法连接到 Ollama 服务（{cfg['base_url']}）")
        print("  请确认 Ollama 已启动：ollama serve")
        print(f"  模型已拉取：ollama pull {cfg['model_name']}")
        full_response = "[LLM连接失败]"
    except requests.exceptions.Timeout:
        print(f"\n[错误] LLM 响应超时（>{cfg['timeout']}s），可尝试调大 timeout 配置。")
        full_response = "[LLM超时]"
    except Exception as e:
        print(f"\n[错误] LLM 调用异常：{e}")
        full_response = f"[LLM异常: {e}]"

    print()  # 流式输出后换行
    return full_response


# ══════════════════════════════════════════════════════════════════
# ④ 问答主逻辑
# ══════════════════════════════════════════════════════════════════

def answer(query: str, history: list = None, debug: bool = False) -> tuple:
    """
    完整的 RAG 问答流程：
      查询 → Embedding → ES混合检索 → 构造Prompt → LLM生成 → 返回答案+溯源
    返回：(answer_text, sources, updated_history)
    """
    # 1. 检索
    hits = hybrid_search(query, debug=debug)

    if not hits:
        no_result_msg = "案例库中未找到相关记录，请尝试换个描述方式，或确认已正确导入检修报告数据。"
        print(f"\n🤖 助手：{no_result_msg}")
        return no_result_msg, [], history or []

    # 2. 格式化上下文
    context, sources = format_retrieved_chunks(hits)

    # 3. 调试模式：打印检索到的 chunk
    if debug:
        print("\n" + "═" * 60)
        print("【DEBUG】检索到的 Chunks：")
        print("═" * 60)
        print(context)
        print("═" * 60 + "\n")

    # 4. 构造 Prompt
    prompt = build_prompt(query, context)

    # 5. LLM 流式生成
    print("\n🤖 助手：", end="", flush=True)
    answer_text = stream_llm(prompt, history=history)

    # 6. 打印溯源信息
    print("\n参考案例：")
    for s in sources:
        eoh_str = f"  EOH={s['EOH']}h" if s['EOH'] else ""
        print(f"  [{s['序号']}] {s['报告编号']}  {s['部套名称']}{eoh_str}")

    # 7. 更新对话历史（用原始 query，不含上下文，避免 token 膨胀）
    updated_history = list(history or [])
    updated_history.append({"role": "user",      "content": query})
    updated_history.append({"role": "assistant",  "content": answer_text})

    # 历史轮次上限（保留最近 6 轮 = 12 条消息）
    if len(updated_history) > 12:
        updated_history = updated_history[-12:]

    return answer_text, sources, updated_history


# ══════════════════════════════════════════════════════════════════
# ⑤ 交互式对话循环
# ══════════════════════════════════════════════════════════════════

HELP_TEXT = """
可用命令：
  /help     显示此帮助
  /clear    清空对话历史（重新开始）
  /debug    切换调试模式（显示/隐藏检索到的 chunk）
  /sources  显示上次检索的参考案例详情
  /quit     退出
"""

def interactive_loop(debug: bool = False):
    print("=" * 60)
    print("  燃气轮机检修报告 QA 助手")
    print("  输入 /help 查看命令，输入 /quit 退出")
    print("=" * 60)

    history      = []
    last_sources = []
    _debug       = debug

    while True:
        try:
            user_input = input("\n👤 您：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n再见！")
            break

        if not user_input:
            continue

        # ── 命令处理 ──
        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd in ("/quit", "/exit", "/q"):
                print("再见！")
                break
            elif cmd == "/help":
                print(HELP_TEXT)
            elif cmd == "/clear":
                history = []
                print("✅ 对话历史已清空。")
            elif cmd == "/debug":
                _debug = not _debug
                print(f"✅ 调试模式：{'开启' if _debug else '关闭'}")
            elif cmd == "/sources":
                if last_sources:
                    print("\n📎 上次检索的参考案例详情：")
                    for s in last_sources:
                        print(f"\n  [{s['序号']}] {s['报告编号']}")
                        print(f"      主题：{s['主题']}")
                        print(f"      部套：{s['部套名称']}")
                        if s['EOH']:
                            print(f"      EOH：{s['EOH']}h")
                        print(f"      相关度：{s['相关度得分']}")
                else:
                    print("暂无检索记录，请先提问。")
            else:
                print(f"未知命令：{user_input}，输入 /help 查看可用命令。")
            continue

        # ── 正常问答 ──
        _, last_sources, history = answer(user_input, history=history, debug=_debug)


# ══════════════════════════════════════════════════════════════════
# ⑥ 入口
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="检修报告 QA 助手",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        示例：
          python qa_assistant.py                          # 交互式对话
          python qa_assistant.py --debug                  # 调试模式（打印检索chunk）
          python qa_assistant.py --query "陶瓷套管破损怎么处理"  # 单次问答
        """)
    )
    parser.add_argument("--query",  type=str, help="单次问答模式，直接传入问题")
    parser.add_argument("--debug",  action="store_true", help="打印检索到的 chunk（调试用）")
    parser.add_argument(
        "--top-k", type=int, default=CONFIG["retrieval"]["top_k"],
        help=f"检索返回的 chunk 数量（默认 {CONFIG['retrieval']['top_k']}）"
    )
    args = parser.parse_args()

    # 覆盖配置
    CONFIG["retrieval"]["top_k"] = args.top_k

    if args.query:
        # 单次问答模式
        answer(args.query, history=[], debug=args.debug)
    else:
        # 交互式对话模式
        interactive_loop(debug=args.debug)


if __name__ == "__main__":
    main()