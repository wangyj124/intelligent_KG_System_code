import sys
import os
import json
import logging
import importlib

logger = logging.getLogger(__name__)
SETTINGS = {}

def get_base_path():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.abspath(__file__))

def load_config(filename="qa_config.json"):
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
    动态路由配置。
    app_type: "er" (实体识别) 或 "qa" (问答系统)
    """
    global SETTINGS
    if not SETTINGS:
        load_config()
        
    run_mode = SETTINGS.get("run_mode", {})
    # 获取当前应用激活的领域 (ops 或 maint)
    active_domain = run_mode.get(f"{app_type}_active_domain", "ops")
    domain_cfg = SETTINGS.get("domain_settings", {}).get(active_domain, {})
    
    logger.info(f"正在应用 [{active_domain.upper()}] 领域的配置 (模块: {app_type.upper()})...")

    # 将领域专属的数据库参数，强行覆写到全局配置的对应位置
    SETTINGS.setdefault("servers", {})[f"{app_type}_server"] = {
        "host": "0.0.0.0",
        "port": domain_cfg.get(f"{app_type}_port", 8000)
    }
    
    # 覆写 Neo4j URI
    SETTINGS.setdefault("neo4j", {})["uri"] = domain_cfg.get("neo4j_uri")
    
    # 覆写 Elasticsearch 索引名
    SETTINGS.setdefault("elasticsearch", {})["index_name"] = domain_cfg.get("es_index")
    SETTINGS["elasticsearch"]["task_index"] = domain_cfg.get("es_task")
    SETTINGS["elasticsearch"]["history_index"] = domain_cfg.get("es_history")
    
    # 记录当前激活的领域，方便其他脚本加载 Prompt
    SETTINGS["ACTIVE_DOMAIN_NAME"] = active_domain
    
    return SETTINGS

# 默认加载一次基础配置
load_config()