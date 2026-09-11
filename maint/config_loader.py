"""
config_loader.py —— 配置文件加载模块

职责：
    在模块被导入时自动读取同级目录下的 maint_config.json，
    将解析结果存储到全局变量 SETTINGS，供各模块直接引用。

输入：
    maint_config.json（必须与本文件位于同级目录）
    配置文件结构：
    {
        "servers": { "er_server": { "host": str, "port": int } },
        "llm": {
            "er_type": "local" | "ollama" | "vllm" | "remote_api",
            "qa_type": "local" | "ollama" | "vllm" | "remote_api",
            "remote_api": { "base_url", "model_name", "api_key", "temperature", "max_tokens" },
            "local":      { "model_path", "device" },
            "ollama":     { "base_url", "model_name", ... },
            "vllm":       { "base_url", "model_name", "max_workers", ... }
        },
        "embedding": {
            "type": "local" | "ollama" | "remote_api",
            "local":      { "model_path", "device", "batch_size" },
            "ollama":     { "base_url", "model_name" },
            "remote_api": { "base_url", "api_key", "model_name", "timeout", "batch_size" }
        },
        "neo4j":         { "uri", "user", "password" },
        "elasticsearch": { "hosts": list, "user", "password", "index_name" },
        "retrieval":     { "enabled": bool, "default_method": str }
    }

输出：
    全局变量 SETTINGS (dict)，结构与上述 JSON 一致，
    各模块通过 `from config_loader import SETTINGS` 直接引用。

二次开发提示：
    - 切换 LLM 后端：修改 llm.er_type（影响实体/关系抽取）
    - 切换向量模型：修改 embedding.type（影响 step1_generate_vectors）
    - 更换数据库连接：修改 neo4j / elasticsearch 配置块
    - 打包为 exe 时，配置文件须放在 exe 同级目录
"""

import json
import sys
import os
from pathlib import Path

# 全局配置变量，其他模块通过 `from config_loader import SETTINGS` 获取
SETTINGS = {}


def load_config():
    """
    加载配置文件 maint_config.json 并写入全局 SETTINGS。

    路径策略：
        - 打包为 exe（PyInstaller frozen 模式）：读取 exe 所在目录
        - 源码运行：读取本文件（config_loader.py）所在目录

    异常：
        FileNotFoundError : 配置文件不存在时抛出
        RuntimeError      : JSON 格式错误时抛出
    """
    global SETTINGS

    if getattr(sys, 'frozen', False):
        # PyInstaller 打包后，可执行文件所在目录
        base_path = Path(sys.executable).parent
    else:
        # 源码模式：以本文件所在目录为基准
        base_path = Path(__file__).parent.absolute()

    config_path = base_path / "maint_config.json"

    if not config_path.exists():
        raise FileNotFoundError(
            f"错误: 找不到配置文件: {config_path}\n"
            f"请确保 maint_config.json 位于程序同级目录下。"
        )

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            SETTINGS = json.load(f)
            print(f"成功加载配置文件: {config_path}")
            print(f"   当前 LLM 模式: {SETTINGS['llm'].get('er_type', 'local')}")
    except Exception as e:
        raise RuntimeError(f"配置文件解析失败: {e}")


# 模块被首次导入时自动执行配置加载
load_config()
