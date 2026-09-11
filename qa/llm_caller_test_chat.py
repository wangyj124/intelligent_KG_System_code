import json
import requests
from typing import Generator
from threading import Thread
import logging

logger = logging.getLogger(__name__)

# 存储当前使用的配置和模型实例
CURRENT_CONFIG = {}
LOCAL_MODEL_INSTANCE = {"tokenizer": None, "model": None}

def init_llm_model(llm_config: dict):
    """
    根据配置初始化 LLM
    """
    global CURRENT_CONFIG
    CURRENT_CONFIG = llm_config
    mode = llm_config.get("qa_type", "local")
    
    logger.info(f"正在初始化 LLM，模式: {mode}")

    if mode == "local":
        _init_local_model(llm_config["local"]["model_path"])
    elif mode == "ollama":
        _check_ollama_connection(llm_config["ollama"])
    elif mode == "openai_api": 
        _check_openai_connection(llm_config["openai_api"])
    else:
        raise ValueError(f"不支持的 LLM 模式: {mode}")

def _init_local_model(model_path):
    """初始化本地 Transformers 模型"""
    global LOCAL_MODEL_INSTANCE
    # 延迟导入，避免Ollama模式下安装torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    logger.info(f"正在加载本地模型: {model_path} ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        ).eval()
        LOCAL_MODEL_INSTANCE["tokenizer"] = tokenizer
        LOCAL_MODEL_INSTANCE["model"] = model
        logger.info("本地模型加载完成")
    except Exception as e:
        logger.error(f"本地模型加载失败: {e}")
        raise e

def _check_ollama_connection(ollama_config):
    """检查 Ollama 服务器连通性"""
    base_url = ollama_config["base_url"]
    try:
        # 健康检查
        resp = requests.get(base_url, timeout=5)
        if resp.status_code == 200:
            logger.info(f"Ollama 服务器连接成功: {base_url}")
        else:
            logger.warning(f"Ollama 服务器响应异常: {resp.status_code}")
    except Exception as e:
        logger.warning(f"无法连接到 Ollama 服务器: {e} (将在调用时重试)")


def _check_openai_connection(cfg):
    """检查 OpenAI API 服务器连通性"""
    base_url = cfg["base_url"].rstrip("/")
    url = f"{base_url}/models"
    headers = {"Authorization": f"Bearer {cfg.get('api_key')}"}
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            logger.info(f"OpenAI标准接口连接成功: {base_url}")
        else:
            logger.warning(f"OpenAI标准接口响应异常: {resp.status_code}")
    except Exception as e:
        logger.warning(f"无法连接到 API 服务器: {e} (将在调用时重试)")

def call_llm_stream(prompt: str, context: str) -> Generator[str, None, None]:
    """
    统一的流式调用入口
    """
    mode = CURRENT_CONFIG.get("qa_type", "local")
    
    if mode == "local":
        yield from _call_local_stream(prompt, context)
    elif mode == "ollama":
        yield from _call_ollama_stream(prompt, context)
    elif mode == "openai_api":
        yield from _call_openai_stream(prompt, context)
    else:
        yield f"配置错误: 未知的模型类型 {mode}"

def _call_local_stream(prompt: str, context: str):
    """本地模型调用逻辑 (保持原有逻辑)"""
    from transformers import TextIteratorStreamer
    
    tokenizer = LOCAL_MODEL_INSTANCE["tokenizer"]
    model = LOCAL_MODEL_INSTANCE["model"]
    
    if not tokenizer or not model:
        yield "系统错误: 本地模型未初始化"
        return

    try:
        messages = [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", padding=True).to(model.device)
        
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = {
            **inputs, 
            # 动态读取配置，找不到则给个足够大的默认值
            "max_new_tokens": CURRENT_CONFIG.get("local", {}).get("max_new_tokens", 4096), 
            "temperature": CURRENT_CONFIG.get("local", {}).get("temperature", 0.2), 
            "do_sample": True, 
            "streamer": streamer
        }
        
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for new_text in streamer:
            yield new_text
        thread.join()
        
    except Exception as e:
        logger.error(f"本地推理出错: {e}")
        yield f"模型调用失败: {e}"

def _call_ollama_stream(prompt: str, context: str):
    """Ollama API 调用逻辑"""
    cfg = CURRENT_CONFIG["ollama"]
    url = f"{cfg['base_url']}/api/chat"
    payload = {
        "model": cfg["model_name"],
        "messages": [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt}
        ],
        "stream": True,
        "options": {
            # 动态读取配置，如果没有则使用默认值
            "temperature": cfg.get("temperature", 0.2),
            "num_predict": cfg.get("num_predict", 8000),
            # 防止被Ollama的默认2048截断RAG前文
            "num_ctx": 8192
        }
    }

    try:
        with requests.post(url, json=payload, stream=True, timeout=60) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    try:
                        chunk_json = json.loads(line)
                        content = chunk_json.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk_json.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        logger.error(f"Ollama API 调用失败: {e}")
        yield f"服务器模型调用失败: {e}"

def _call_openai_stream(prompt: str, context: str):
    """OpenAI API 调用逻辑"""
    cfg = CURRENT_CONFIG["openai_api"]
    base_url = cfg["base_url"].rstrip("/")
    url = f"{base_url}/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {cfg.get('api_key')}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": cfg["model_name"],
        "messages": [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt}
        ],
        "stream": True,
        "temperature": cfg.get("temperature", 0.2),
        "max_tokens": cfg.get("max_tokens", 4096)
    }

    try:
        with requests.post(url, json=payload, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            # 解析 SSE 数据流
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith("data: "):
                        data_str = line_str[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data_json = json.loads(data_str)
                            # 提取 delta.content
                            content = data_json.get("choices", [{}])[0].get("delta", {}).get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            continue
    except Exception as e:
        logger.error(f"OpenAI API 调用失败: {e}")
        yield f"服务器模型调用失败: {e}"

# 非流式直接拼接流式结果
def call_llm(prompt: str, context: str, stream: bool = False) -> str:
    generator = call_llm_stream(prompt, context)
    full_text = "".join([chunk for chunk in generator])
    return full_text