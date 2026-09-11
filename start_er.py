import sys
import os
import json
import uvicorn

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "config.json")
    
    # 1. 动态读取 root 目录下的 config.json
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        active_domain = config_data.get("system_mode", {}).get("active_er_domain", "ops")
    except Exception as e:
        print(f" 读取 config.json 失败或文件不存在 ({e})，系统将默认启动 [ops] 领域。")
        active_domain = "ops"

    print(f" 检测到配置文件指定启动领域: [{active_domain.upper()}]")

    # 2. 根据指定的领域，动态插入对应 .so 的路径并导入
    if active_domain == "ops":
        sys.path.insert(0, os.path.join(current_dir, "ops"))
        from ops.config_loader import apply_domain_config
        from ops.api_server import app 
        cfg = apply_domain_config(app_type="er")
        domain_name = "OPS (维保)"
        
    elif active_domain == "maint":
        # 将 maint 目录加入环境变量最高优先级
        sys.path.insert(0, os.path.join(current_dir, "maint"))
        
        # 【高级自适应补丁：Monkey Patching】
        # 1. 先导入同事旧版的 config_loader
        import config_loader 
        
        # 2. 如果同事的代码里没有 apply_domain_config 函数，我们就在内存里动态给它贴一个补丁
        if not hasattr(config_loader, 'apply_domain_config'):
            # 伪造一个同名函数，调用它会直接返回同事已经加载好的 SETTINGS 字典
            config_loader.apply_domain_config = lambda app_type="er": config_loader.SETTINGS
            
        # 同步注入到 maint 命名空间下，防患于未然
        sys.modules['maint.config_loader'] = config_loader
        
        # 3. 现在再导入同事的 api_server，它内部怎么引用都不会报错了
        from maint.api_server import app 
        cfg = config_loader.SETTINGS
        domain_name = "MAINT (检修)"
        
    else:
        print(f" 错误: 不支持的 active_er_domain 设定值 '{active_domain}'，必须是 'ops' 或 'maint'。")
        sys.exit(1)

    # 3. 加载配置并启动 Uvicorn 引擎
    er_conf = cfg.get("servers", {}).get("er_server", {})
    host = er_conf.get("host", "0.0.0.0")
    
    # 获取对应领域的端口 (优先从内层配置取，若无则给默认兜底)
    default_port = 30007 if active_domain == "ops" else 30005
    port = int(er_conf.get("port", default_port))
    
    print("-" * 60)
    print(f" 正在启动 实体识别流水线系统 {domain_name}")
    print(f" 服务运行在 {host}:{port}")
    print("-" * 60)
    
    uvicorn.run(app, host=host, port=port)