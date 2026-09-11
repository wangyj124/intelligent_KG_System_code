"""
config_loader.py —— 多域配置加载模块（ops 专用）

职责：
    加载基础配置文件（ops_config.json / config_all.json），
    并根据调用方指定的应用类型（er / qa）和激活域，动态覆写数据库连接参数，
    供各模块通过 apply_domain_config() 获取当前域的最终配置。

与 maint/config_loader.py 的区别：
    maint 版本：单域，直接加载 maint_config.json，无域切换逻辑。
    ops  版本：多域，通过 run_mode 配置项动态选择激活域（ops / maint），
              并将对应域的 neo4j_uri、es_index 等参数覆写到全局 SETTINGS。

输入（apply_domain_config）：
    app_type (str) : 应用模块类型，可选 "er"（实体识别）或 "qa"（问答系统），
                     决定从 run_mode 中读取哪个域的激活配置

输出（apply_domain_config）：
    dict : 覆写后的完整 SETTINGS，与调用方直接引用的全局 SETTINGS 同一对象。
    覆写项包括：
        servers.<app_type>_server.port : 域专属服务端口
        neo4j.uri                      : 域专属 Neo4j Bolt 地址
        elasticsearch.index_name       : 域专属向量索引名
        elasticsearch.task_index       : 域专属任务状态索引名
        elasticsearch.history_index    : 域专属历史记录索引名
        ACTIVE_DOMAIN_NAME             : 当前激活域名（字符串，供其他模块读取）

配置文件结构（config_all.json 示例）：
    {
        "run_mode": {
            "er_active_domain": "ops",   # 实体识别模块激活的域
            "qa_active_domain": "ops"    # 问答模块激活的域
        },
        "domain_settings": {
            "ops":  { "neo4j_uri": "bolt://...", "es_index": "ops_chunks", ... },
            "maint":{ "neo4j_uri": "bolt://...", "es_index": "maint_chunks", ... }
        },
        "llm": { ... },
        "embedding": { ... },
        "neo4j": { ... },           # 会被 apply_domain_config 覆写
        "elasticsearch": { ... }    # 会被 apply_domain_config 覆写
    }

二次开发提示：
    - 新增域：在 domain_settings 中添加新域名及其数据库配置
    - 切换激活域：修改 run_mode.<app_type>_active_domain 字段
    - 新增覆写参数：在 apply_domain_config() 的覆写区域添加对应逻辑
"""

import os
import sys
import json
import logging
import importlib

logger = logging.getLogger(__name__)

# 全局配置变量，其他模块通过 apply_domain_config() 获取后直接引用
SETTINGS = {}


def get_base_path():
    """
    获取配置文件的基准目录路径。

    返回：
        str : 打包模式下为 exe 所在目录；源码模式下为本文件所在目录
    """
    if getattr(sys, 'frozen', False):
        # PyInstaller 打包后，可执行文件所在目录
        return os.path.dirname(sys.executable)
    else:
        # 源码运行模式
        return os.path.dirname(os.path.abspath(__file__))


def load_config(filename="ops_config.json"):
    """
    加载基础配置文件并写入全局 SETTINGS。

    参数：
        filename (str) : 配置文件名，默认 "ops_config.json"；
                         多域部署时可传入 "config_all.json"

    返回：
        dict : 解析后的配置字典（同时写入全局 SETTINGS）

    路径查找策略：
        1. 优先在 get_base_path() 目录下查找
        2. 若不存在则尝试以 filename 作为绝对/相对路径直接打开
        3. 仍不存在则抛出 FileNotFoundError
    """
    global SETTINGS
    base_path = get_base_path()
    config_path = os.path.join(base_path, filename)

    if not os.path.exists(config_path):
        if os.path.exists(filename):
            config_path = filename
        else:
            raise FileNotFoundError(f"配置文件未找到: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        SETTINGS = json.load(f)
    return SETTINGS


def apply_domain_config(app_type="er"):
    """
    动态路由配置：根据 app_type 读取激活域，并将域专属参数覆写到全局 SETTINGS。

    输入：
        app_type (str) : 应用模块类型，可选 "er"（实体识别流水线）或 "qa"（问答系统）
                         决定从 run_mode 中读取 er_active_domain 还是 qa_active_domain

    输出：
        dict : 覆写完成后的全局 SETTINGS（含域专属的 neo4j / es 配置）
               同时修改全局 SETTINGS 对象，调用方无需重新赋值

    覆写内容：
        - servers.<app_type>_server.port → 域专属服务端口
        - neo4j.uri                      → 域专属 Neo4j Bolt 地址
        - elasticsearch.index_name       → 域专属向量检索索引名
        - elasticsearch.task_index       → 域专属任务状态索引名
        - elasticsearch.history_index    → 域专属历史记录索引名
        - ACTIVE_DOMAIN_NAME             → 当前激活域名字符串

    典型调用（在各子模块顶层）：
        from config_loader import apply_domain_config
        SETTINGS = apply_domain_config(app_type="er")
    """
    # 若 SETTINGS 为空，先加载基础配置
    if not SETTINGS:
        load_config()

    # 从 run_mode 中读取当前 app_type 激活的域名（如 "ops" 或 "maint"）
    run_mode = SETTINGS.get("run_mode", {})
    active_domain = run_mode.get(f"{app_type}_active_domain", "ops")
    domain_cfg = SETTINGS.get("domain_settings", {}).get(active_domain, {})

    logger.info(f"正在应用 [{active_domain.upper()}] 领域的配置 (模块: {app_type.upper()})...")

    # ── 覆写服务端口 ──────────────────────────────────────────────
    SETTINGS.setdefault("servers", {})[f"{app_type}_server"] = {
        "host": "0.0.0.0",
        "port": domain_cfg.get(f"{app_type}_port", 8000)
    }

    # ── 覆写 Neo4j 连接地址 ────────────────────────────────────────
    SETTINGS.setdefault("neo4j", {})["uri"] = domain_cfg.get("neo4j_uri")

    # ── 覆写 Elasticsearch 索引名 ──────────────────────────────────
    SETTINGS.setdefault("elasticsearch", {})["index_name"] = domain_cfg.get("es_index")
    SETTINGS["elasticsearch"]["task_index"]    = domain_cfg.get("es_task")
    SETTINGS["elasticsearch"]["history_index"] = domain_cfg.get("es_history")

    # ── 记录当前激活域名，供其他模块读取（如 generate_prompt_relation）──
    SETTINGS["ACTIVE_DOMAIN_NAME"] = active_domain

    return SETTINGS


# 模块被首次导入时自动加载基础配置（不做域切换，域切换由调用方显式调用 apply_domain_config）
load_config()
