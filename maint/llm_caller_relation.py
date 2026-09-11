"""
llm_caller_relation.py —— LLM 统一调用路由模块

职责：
    对外提供唯一入口函数 call_llm()，内部根据配置文件中的 llm.er_type 字段，
    将请求路由到对应的后端实现（local / ollama / vllm / remote_api）。
    各步骤（实体识别、关系抽取、系统分类）均通过此模块调用 LLM，无需关心底层细节。

输入（call_llm 的调用方）：
    prompt  (str) : 用户侧 Prompt，由 generate_prompt_relation.py 生成
    context (str) : 系统侧 Prompt（System Message），由 generate_prompt_relation.py 生成
    mode    (str) : 调用场景标识，可选 "entity" / "relation" / "classification"，
                   当前仅用于日志区分，不影响路由逻辑

输出：
    str : LLM 返回的原始文本，由 parsers.py 进一步解析

后端说明：
    ┌─────────────┬────────────────────────────────────────────────────────┐
    │ er_type     │ 说明                                                   │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ local       │ 加载本地 HuggingFace 权重，适合离线环境（首次调用慢）  │
    │ ollama      │ 调用本机 Ollama 服务，适合单机开发调试                 │
    │ vllm        │ 调用 vLLM HTTP 服务，支持并发，适合批量生产            │
    │ remote_api  │ 调用远程 OpenAI 兼容接口（DeepSeek / Moonshot 等）     │
    └─────────────┴────────────────────────────────────────────────────────┘

二次开发提示：
    - 切换后端：修改 maint_config.json 中的 llm.er_type 字段即可
    - 新增后端：在本文件添加 call_xxx() 函数，并在 call_llm() 的路由分支中注册
    - 本地模型采用懒加载（首次 call_llm 时才加载权重），避免未使用时占用显存
"""

import requests
import json
import torch
from config_loader import SETTINGS

# 本地模型的全局实例（懒加载，避免在非 local 模式下占用显存）
tokenizer = None
model = None


def init_local_model():
    """
    初始化本地 HuggingFace 模型（懒加载）。
    首次调用时加载权重，后续复用已加载的实例，避免重复加载。

    配置来源：maint_config.json -> llm.local
        model_path (str) : HuggingFace 模型目录路径
        device     (str) : 推理设备，如 "cuda" / "cpu"
    """
    global tokenizer, model
    if model is not None:
        return  # 已加载则直接返回，避免重复初始化

    from transformers import AutoModelForCausalLM, AutoTokenizer
    conf = SETTINGS["llm"]["local"]
    print(f"正在加载本地模型: {conf['model_path']} ...")

    tokenizer = AutoTokenizer.from_pretrained(conf["model_path"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        conf["model_path"],
        device_map="auto",       # 自动分配 GPU/CPU
        torch_dtype=torch.float16,
        trust_remote_code=True
    ).eval()


def call_ollama(prompt, context):
    """
    调用本机 Ollama HTTP 接口（/api/generate）。

    配置来源：maint_config.json -> llm.ollama
        base_url   (str) : Ollama 服务地址，如 "http://127.0.0.1:11434"
        model_name (str) : 已拉取的模型名称，如 "qwen2.5:14b"

    参数：
        prompt  (str) : 用户侧 Prompt
        context (str) : 系统角色描述

    返回：
        str : Ollama 返回的 response 字段内容；异常时返回空字符串
    """
    conf = SETTINGS["llm"]["ollama"]
    base_url = conf["base_url"]

    # 兼容 base_url 末尾带或不带 "/api/generate" 的两种写法
    if not base_url.endswith("/api/generate"):
        api_url = f"{base_url.rstrip('/')}/api/generate"
    else:
        api_url = base_url

    payload = {
        "model": conf["model_name"],
        "prompt": f"{context}\n\n{prompt}",  # Ollama 不区分 system/user，拼接传入
        "stream": False,
        "options": {"temperature": 0.1}
    }

    try:
        resp = requests.post(api_url, json=payload, timeout=60)
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
        else:
            return f"Error: {resp.text}"
    except Exception as e:
        print(f"Ollama 调用失败: {e}")
        return ""


def call_vllm(prompt, context):
    """
    调用 vLLM HTTP 服务（OpenAI Chat Completions 协议）。
    适合并发批量处理，与 extract_entities / extract_relations 的多线程配合使用。

    配置来源：maint_config.json -> llm.vllm
        base_url    (str)   : vLLM 服务地址，如 "http://127.0.0.1:8005/v1"
        model_name  (str)   : 模型名称（与 vLLM 启动参数一致）
        temperature (float) : 采样温度，建议 0.1~0.2 以保证输出稳定
        max_tokens  (int)   : 最大输出 token 数
        max_workers (int)   : 线程并发数（在 extract_entities/relations 中读取）

    参数：
        prompt  (str) : 用户侧 Prompt
        context (str) : 系统侧 Prompt

    返回：
        str : 模型生成的文本内容；异常时返回空字符串
    """
    conf = SETTINGS["llm"]["vllm"]
    base_url = conf["base_url"].rstrip('/')
    api_url = f"{base_url}/chat/completions"

    payload = {
        "model": conf["model_name"],
        "messages": [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt}
        ],
        "temperature": conf.get("temperature", 0.1),
        "max_tokens": conf.get("max_tokens", 8000),
        "stream": False
    }

    try:
        resp = requests.post(api_url, json=payload, timeout=300)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            print(f"vLLM 响应异常: {resp.text}")
            return ""
    except Exception as e:
        print(f"vLLM 调用网络异常: {e}")
        return ""


def call_remote_api(prompt, context):
    """
    调用远程 OpenAI 兼容接口（Chat Completions 协议）。
    兼容 OpenAI 官方、DeepSeek、Moonshot、One-API 中转等服务。

    配置来源：maint_config.json -> llm.remote_api
        base_url    (str)   : API 基础地址，如 "https://api.deepseek.com"
        api_key     (str)   : 鉴权密钥
        model_name  (str)   : 模型名称，如 "deepseek-chat"
        temperature (float) : 采样温度
        max_tokens  (int)   : 最大输出 token 数
        timeout     (int)   : 请求超时秒数，默认 300

    参数：
        prompt  (str) : 用户侧 Prompt
        context (str) : 系统侧 Prompt

    返回：
        str : 模型生成的文本内容；异常时返回空字符串
    """
    conf = SETTINGS["llm"].get("remote_api")
    if not conf:
        raise ValueError("配置文件中未找到 llm.remote_api 配置块")

    base_url = conf["base_url"].rstrip('/')
    api_url = f"{base_url}/chat/completions"
    api_key = conf.get("api_key", "")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": conf["model_name"],
        "messages": [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt}
        ],
        "temperature": conf.get("temperature", 0.2),
        "max_tokens": conf.get("max_tokens", 4096),
        "stream": False
    }

    try:
        resp = requests.post(
            api_url,
            headers=headers,
            json=payload,
            timeout=conf.get("timeout", 300)
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            print(f"Remote API 响应异常 [{resp.status_code}]: {resp.text}")
            return ""
    except Exception as e:
        print(f"Remote API 调用网络异常: {e}")
        return ""


def call_local(prompt, context):
    """
    调用本地加载的 HuggingFace 模型进行推理。
    首次调用会触发 init_local_model() 完成模型加载。

    参数：
        prompt  (str) : 用户侧 Prompt
        context (str) : 系统侧 Prompt

    返回：
        str : 模型解码后的文本（去除输入部分，仅保留新生成内容）
    """
    init_local_model()
    messages = [
        {"role": "system", "content": context},
        {"role": "user", "content": prompt}
    ]
    # 使用模型自带的 chat template 编码为 token ids
    inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(inputs, max_new_tokens=512)

    # 只解码新生成的 token，去除输入部分
    response = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
    return response.strip()


def call_llm(prompt, context, mode="entity"):
    """
    LLM 统一调用入口，根据配置路由到对应后端。

    参数：
        prompt  (str) : 用户侧 Prompt（由 generate_prompt_relation.py 生成）
        context (str) : 系统侧 Prompt（由 generate_prompt_relation.py 生成）
        mode    (str) : 调用场景标识，可选 "entity" / "relation" / "classification"
                        当前版本仅用于外部日志区分，不影响路由逻辑

    返回：
        str : LLM 返回的原始文本，由调用方（parsers.py）进一步解析

    路由规则（读取 maint_config.json -> llm.er_type）：
        "remote_api" → call_remote_api()
        "vllm"       → call_vllm()
        "ollama"     → call_ollama()
        "local"      → call_local()
        其他         → 返回错误提示字符串
    """
    llm_type = SETTINGS["llm"].get("er_type", "local")

    if llm_type == "remote_api":
        return call_remote_api(prompt, context)
    elif llm_type == "vllm":
        return call_vllm(prompt, context)
    elif llm_type == "ollama":
        return call_ollama(prompt, context)
    elif llm_type == "local":
        return call_local(prompt, context)
    else:
        return f"Error: 未知的 LLM 类型: {llm_type}"
