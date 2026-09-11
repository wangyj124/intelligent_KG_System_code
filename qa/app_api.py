from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json
import time
import asyncio
from datetime import datetime
import logging
from typing import Generator
import os

# 配置加载
from config_loader import apply_domain_config, SETTINGS

# 导入业务逻辑 
from chat_db import (
    Neo4jHandler, 
    ESHandler, 
    process_question,
    generate_conversation_summary
)
# 导入模型初始化函数
from llm_caller_test_chat import init_llm_model

# 配置日志
LOG_FORMAT = "[%(asctime)s] %(levelname)s:%(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=DATE_FORMAT)
logger = logging.getLogger(__name__)

# 全局变量
neo4j_handler = None
es_handler = None
current_model_name = "Unknown"

# ==================== 日志辅助函数 ====================
def print_log(message: str):
    """打印带有当前时间戳的日志"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{current_time}] {message}")

# 定义生命周期管理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    global neo4j_handler, es_handler, current_model_name
    
    logger.info("正在启动服务...")
    
    try:
        # 声明身份为 qa，动态加载当前领域的专属配置
        cfg = apply_domain_config(app_type="qa")
        logger.info(f"配置加载成功 (当前激活领域: {cfg.get('ACTIVE_DOMAIN_NAME', 'unknown')})")
    except Exception as e:
        logger.error(f"无法加载配置文件: {e}")
        raise e

    try:
        llm_cfg = cfg["llm"]
        if llm_cfg.get("qa_type") == "local":  
            current_model_name = os.path.basename(llm_cfg["local"]["model_path"])
        elif llm_cfg.get("qa_type") == "ollama":
            current_model_name = llm_cfg["ollama"]["model_name"]
        elif llm_cfg.get("qa_type") == "openai_api": 
            current_model_name = llm_cfg["openai_api"]["model_name"]
            
        init_llm_model(llm_cfg)
    except Exception as e:
        logger.error(f"模型初始化失败: {e}")
        raise e

    logger.info("正在初始化数据库连接及向量模型...")
    try:
        neo4j_cfg = cfg["neo4j"]
        neo4j_handler = Neo4jHandler(
            neo4j_cfg["uri"], 
            neo4j_cfg["user"], 
            neo4j_cfg["password"]
        )
        
        es_cfg = cfg["elasticsearch"]
        embed_cfg = cfg.get("embedding", {})
        embed_type = embed_cfg.get("type", "local")
        
        if embed_type == "local":
            vector_model_info = embed_cfg.get("local", {}).get("model_path")
            logger.info(f"QA使用本地向量模型: {vector_model_info}")
        elif embed_type == "ollama":  
            # 拼接ollama的完整请求地址或者传入模型名
            ollama_cfg = embed_cfg.get("ollama", {})
            vector_model_info = {
                "type": "ollama",
                "base_url": ollama_cfg.get("base_url"),
                "model_name": ollama_cfg.get("model_name")
            }
            logger.info(f"QA使用Ollama向量模型: {ollama_cfg.get('model_name')}")
        elif embed_type == "openai_api": 
            openai_cfg = embed_cfg.get("openai_api", {})
            vector_model_info = {
                "type": "openai_api",
                "base_url": openai_cfg.get("base_url"),
                "model_name": openai_cfg.get("model_name"),
                "api_key": openai_cfg.get("api_key")
            }
            logger.info(f"QA使用OpenAI标准向量模型: {openai_cfg.get('model_name')}")
        
        es_handler = ESHandler(
            hosts=es_cfg["hosts"], 
            http_auth=(es_cfg["user"], es_cfg["password"]),
            index_name=es_cfg["index_name"],
            history_index_name=es_cfg.get("history_index", "chat_history"), 
            model_path=vector_model_info  # 动态传入路径或包含ollama配置的字典
        )
        # ==========================================
        logger.info(" 数据库及向量模型加载成功")
    except Exception as e:
        logger.error(f"数据库连接或向量模型加载失败: {e}")
        raise e
    
    yield 
    
    if neo4j_handler:
        neo4j_handler.close()
    logger.info("数据库连接已关闭")

app = FastAPI(lifespan=lifespan)

class Question(BaseModel):
    question: str
    conversation_id: str
    debug: bool = False

# ==================== 1. 聊天问答接口 ====================
def format_stream_response_generator(question: str, conversation_id: str, debug_mode: bool = False) -> Generator[str, None, None]:
    start_time = time.time()

    print("\n")
    print_log(f" 收到问答请求 | ID: {conversation_id} | 问题: {question}")
    print("-" * 80)

    try:
        history_summary = es_handler.get_latest_summary(conversation_id) if conversation_id else ""
        if history_summary:
            print_log(f" 历史摘要: {history_summary[:100]}...")

        result = process_question(
            question, 
            neo4j_handler, 
            es_handler, 
            conversation_history=history_summary, 
            stream=True
        )

        used_chunks = result.get('used_chunks', [])
        
        print_log(f" 检索完成 | 召回 {len(used_chunks)} 个文本块")
        print("-" * 80)

        response_generator = result['answer']
        full_response = ""
        buffer = ""

        # 流式打字机输出
        for chunk in response_generator:
            if not chunk: continue
            full_response += chunk
            
            if debug_mode:
                yield chunk
            else:
                buffer += chunk
                while len(buffer) > 10:
                    out = buffer[:10]
                    buffer = buffer[10:]
                    yield json.dumps({"model": current_model_name, "content": out, "done": False}, ensure_ascii=False) + "\n"

        if not debug_mode:
            yield json.dumps({"model": current_model_name, "content": buffer, "done": True}, ensure_ascii=False) + "\n"

        attribution_data = {"modified_answer": full_response, "references": []}
        
        if conversation_id and full_response:
            print_log(" 正在执行后台语义归因、去重及角标注入...")
            new_summary = generate_conversation_summary(history_summary, question, full_response)
            
            attribution_data = es_handler.save_conversation(
                conversation_id=conversation_id, 
                question=question, 
                answer=full_response, 
                summary=new_summary, 
                used_chunks=used_chunks
            )

        cost = time.time() - start_time
        print_log(f" 问答处理完成 | ID: {conversation_id} | 总耗时: {cost:.2f}s")
        print("\n")

        modified_answer = attribution_data.get("modified_answer", full_response)
        precise_references = attribution_data.get("references", [])
        
        reference_chunks = precise_references
        doc_aggs_set = set([c['document_name'] for c in reference_chunks if c.get('document_name')])
                    
        doc_aggs = [{"doc_name": name} for name in doc_aggs_set]

        final_data_pack = {
            "answer": modified_answer,
            "time_cost": f"{cost:.2f}s",
            "reference": {
                "chunks": reference_chunks,
                "doc_aggs": doc_aggs
            },
            "conversation_id": conversation_id
        }

        if debug_mode:
            debug_result = {
                "answer": modified_answer,
                "reference": final_data_pack["reference"]
            }
            yield f"\n\n{json.dumps(debug_result, ensure_ascii=False, indent=2)}\n"
            yield f"\n[System] 耗时: {cost:.2f}s\n"
        else:
            final_api_response = {
                "code": 0,
                "message": "success",
                "data": final_data_pack
            }
            yield json.dumps(final_api_response, ensure_ascii=False) + "\n"
            
    except Exception as e:
        logger.error(f"处理请求时出错: {e}")
        print_log(f" 错误: {str(e)}")
        if not debug_mode:
            yield json.dumps({"model": current_model_name, "content": "【系统错误】", "done": True}, ensure_ascii=False) + "\n"
            yield json.dumps({"code": 500, "message": str(e), "data": {}}, ensure_ascii=False) + "\n"
        else:
            yield f"\n[ERROR] {str(e)}\n"

@app.post("/ask")
async def ask(q: Question):
    """流式问答接口"""
    return StreamingResponse(
        format_stream_response_generator(q.question, q.conversation_id, q.debug),
        media_type="text/plain" if q.debug else "application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )

# ==================== 2. 聊天历史接口 ====================
@app.get("/history/{conversation_id}")
async def get_history(conversation_id: str):
    """历史聊天记录接口"""
    print_log(f" 收到获取历史记录请求 | ID: {conversation_id}")
    
    if not es_handler:
        return {"code": 500, "message": "Database service not initialized", "data": []}
    
    try:
        records = es_handler.get_conversation_history(conversation_id)
        formatted_data = []
        
        for idx, record in enumerate(records, 1):
            messages = [
                {
                    "content": record.get("question", ""),
                    "role": "user"
                },
                {
                    "content": record.get("answer", ""), 
                    "role": "assistant"
                }
            ]
            
            ref_chunks = record.get("unique_references", [])
            doc_aggs_set = set()
            
            for chunk in ref_chunks:
                if chunk.get("document_name"):
                    doc_aggs_set.add(chunk.get("document_name"))
                    
            doc_aggs = [{"doc_name": name} for name in doc_aggs_set]
            
            formatted_data.append({
                "conversation_id": conversation_id,
                "turn_id": record.get("turn_id", idx), 
                "message": messages,
                "reference": [{
                    "chunks": ref_chunks,
                    "doc_aggs": doc_aggs
                }]
            })
            
        print_log(f" 获取历史记录完成 | ID: {conversation_id} | 共 {len(formatted_data)} 轮")
        return {
            "code": 0,
            "message": "success",
            "data": formatted_data
        }
        
    except Exception as e:
        logger.error(f"获取历史记录出错: {e}")
        print_log(f" 获取历史记录失败 | ID: {conversation_id} | 错误: {e}")
        return {"code": 500, "message": str(e), "data": []}

# ==================== 3. 辅助接口 ====================
@app.delete("/history/{conversation_id}")
async def clear_history(conversation_id: str):
    """清空指定会话的聊天记录"""
    print_log(f" 收到清除历史记录请求 | ID: {conversation_id}")
    
    if not es_handler:
        return {"code": 500, "message": "Database not initialized"}
        
    try:
        deleted_count = es_handler.delete_conversation(conversation_id)
        print_log(f" 清除历史记录完成 | ID: {conversation_id} | 共删除 {deleted_count} 轮数据")
        return {
            "code": 0,
            "message": f"success, deleted {deleted_count} turns",
            "data": {"deleted_count": deleted_count}
        }
    except Exception as e:
        logger.error(f"清理历史记录出错: {e}")
        print_log(f" 清除历史记录失败 | ID: {conversation_id} | 错误: {e}")
        return {"code": 500, "message": str(e)}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "neo4j": neo4j_handler is not None,
        "es": es_handler is not None,
        "model": current_model_name
    }

if __name__ == "__main__":
    import uvicorn
    # 导入配置加载器
    from config_loader import apply_domain_config
    
    cfg = apply_domain_config(app_type="qa")
    qa_conf = cfg.get("servers", {}).get("qa_server", {})
    host = qa_conf.get("host", "0.0.0.0")
    port = int(qa_conf.get("port", 8003)) 
    
    print_log(f"正在启动 问答系统 (QA_Server) 运行在 {host}:{port}")

    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["access"]["fmt"] = "[%(asctime)s] %(levelprefix)s %(client_addr)s - \"%(request_line)s\" %(status_code)s"
    log_config["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    log_config["formatters"]["default"]["fmt"] = "[%(asctime)s] %(levelprefix)s %(message)s"
    log_config["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"

    uvicorn.run(app, host=host, port=port, access_log=True, timeout_keep_alive=30, log_config=log_config)