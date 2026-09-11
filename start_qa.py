import sys
import os
import uvicorn

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, "qa"))

from qa.config_loader import apply_domain_config
from qa.app_api import app  # 直接从编译好的 app_api.so 中引入 app 实例

if __name__ == "__main__":
    cfg = apply_domain_config(app_type="qa")
    qa_conf = cfg.get("servers", {}).get("qa_server", {})
    host = qa_conf.get("host", "0.0.0.0")
    port = int(qa_conf.get("port", 8003)) 
    
    print(f"正在启动 问答系统 (QA_Server) 运行在 {host}:{port}")
    uvicorn.run(app, host=host, port=port)