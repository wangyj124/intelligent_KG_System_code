import json
import sys
import os
from pathlib import Path

# 全局配置变量
SETTINGS = {}

def load_config():
    """
    加载配置文件：
    """
    global SETTINGS
    
    if getattr(sys, 'frozen', False):
        # 打包后的 exe 所在目录
        base_path = Path(sys.executable).parent
    else:
        # 源代码所在目录
        base_path = Path(__file__).parent.absolute()
        
    config_path = base_path / "config.json"
    
    if not config_path.exists():
        raise FileNotFoundError(f"错误: 找不到配置文件: {config_path}\n请确保 config.json 位于程序同级目录下。")

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            SETTINGS = json.load(f)
            print(f"成功加载配置文件: {config_path}")
            print(f"   当前 LLM 模式: {SETTINGS['llm'].get('er_type', 'local')}")
    except Exception as e:
        raise RuntimeError(f"配置文件解析失败: {e}")

# 模块被导入时自动加载
load_config()