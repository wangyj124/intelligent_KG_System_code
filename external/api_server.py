import os
import shutil
import uuid
import contextlib 
import traceback  
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException
import hashlib
from elasticsearch.helpers import scan
from task_tracking import ACTIVE_STATUSES, TaskHeartbeat, progress_snapshot
from datetime import datetime
from elasticsearch import Elasticsearch
import logging
import threading
import subprocess
import requests
import time
from urllib.parse import urlparse

# 导入配置加载器
from config_loader import apply_domain_config
SETTINGS = apply_domain_config(app_type="er")

import pipeline_manager 
import clean_data

# ================= 日志系统初始化 =================
LOG_FORMAT = "[%(asctime)s] %(levelname)s:%(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=DATE_FORMAT)
logger = logging.getLogger(__name__)
logging.getLogger("elastic_transport.transport").setLevel(logging.WARNING)
logging.getLogger("elasticsearch").setLevel(logging.WARNING)
logging.getLogger("accelerate").setLevel(logging.WARNING)

def print_log(message: str):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{current_time}] {message}")

BASE_DIR = Path(__file__).resolve().parent 
UPLOAD_DIR = BASE_DIR / "uploaded_docs"
LOG_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "out"

UPLOAD_DIR.mkdir(exist_ok=True, parents=True)
LOG_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# ================= 配置读取 =================
es_conf = SETTINGS["elasticsearch"]
ES_HOSTS = es_conf["hosts"] 
ES_USER = es_conf["user"]
ES_PASS = es_conf["password"]

# 动态读取任务状态索引名
TASK_INDEX = es_conf.get("task_index", "external_pipeline_tasks")

for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(k, None)

print_log(f"正在连接 ES: {ES_HOSTS} ...")
es_client = Elasticsearch(
    ES_HOSTS, 
    basic_auth=(ES_USER, ES_PASS), 
    request_timeout=30
)

def init_task_index():
    if not es_client.indices.exists(index=TASK_INDEX):
        mapping = {
            "mappings": {
                "properties": {
                    "task_id": {"type": "keyword"},
                    "document_name": {"type": "keyword"},
                    "status": {"type": "keyword"}, 
                    "start_time": {"type": "date"},
                    "log_path": {"type": "keyword"},
                    "chunk_log": {"type": "text"} 
                }
            }
        }
        es_client.indices.create(index=TASK_INDEX, body=mapping)
        print_log(f"已创建 ES 索引: {TASK_INDEX}")

init_task_index()
es_client.indices.put_mapping(index=TASK_INDEX, properties={
    **{key: {'type': 'double'} for key in ('heartbeat_epoch', 'progress_epoch', 'interrupted_epoch', 'finished_epoch')},
    **{key: {'type': 'keyword'} for key in ('instance_id', 'stage', 'resumed_from')},
    **{key: {'type': 'long'} for key in ('completed_chunks', 'total_chunks')},
    'error': {'type': 'text'},
})

def update_es_task_log(task_id: str, data: dict):
    try:
        if "current_step_log" in data:
            new_line = data.pop("current_step_log")
            existing_log = ""
            try:
                res = es_client.get(index=TASK_INDEX, id=task_id)
                existing_log = res['_source'].get('chunk_log', "")
            except:
                pass 
            data["chunk_log"] = existing_log + new_line + "\n"

        es_client.update(
            index=TASK_INDEX, 
            id=task_id, 
            body={"doc": data, "doc_as_upsert": True}, 
            refresh=True
        )
    except Exception as e:
        print_log(f" ES 日志更新失败 | Task ID: {task_id} | 错误: {e}")

# ================= 动态 vLLM 资源管理器 =================
class VllmResourceManager:
    def __init__(self):
        self.active_tasks = 0
        self.lock = threading.Lock()
        self.process = None
        
        # 获取 llm 下的各块配置
        llm_settings = SETTINGS.get("llm", {})
        self.vllm_conf = llm_settings.get("vllm", {})
        
        # 读取vllm内部的model_path
        self.model_path = self.vllm_conf.get("model_name", "").strip()
        er_type = llm_settings.get("er_type", "local")
        base_url = self.vllm_conf.get("base_url", "")
        # 判断是否属于需要本地拉起进程的情况
        is_local_vllm = "127.0.0.1" in base_url or "localhost" in base_url
        
        # 如果当前启用了vLLM模式，且需要本地拉起，但又没填路径，直接阻断并抛出清晰的中文报错！
        if er_type == "vllm" and is_local_vllm and not self.model_path:
            error_msg = "【启动失败】检测到使用vLLM模式，但未配置模型物理路径！请在config.json的 'llm' -> 'vllm' -> 'model_path' 中填入绝对路径。"
            print_log(f"{error_msg}")
            raise ValueError(error_msg)

        self.model_name = self.vllm_conf.get("model_name", "qwen2.5-14b")
        self.gpu_memory_utilization = self.vllm_conf.get("gpu_memory_utilization", 0.5)
        
        self.tensor_parallel_size = self.vllm_conf.get("tensor_parallel_size", 1)
        parsed_url = urlparse(base_url if base_url else "http://127.0.0.1:8005/v1")
        self.port = parsed_url.port or 8005
        self.health_url = f"http://{parsed_url.hostname}:{self.port}/v1/models"

    def acquire(self):
        #  如果是 local 或 ollama 模式，直接静默返回，不启动 vLLM
        if SETTINGS.get("llm", {}).get("er_type", "local") != "vllm":
            return

        with self.lock:
            self.active_tasks += 1
            if self.active_tasks == 1:
                print_log("检测到任务，准备动态启动 vLLM 服务占用显存...")
                self._start_vllm()

    def release(self):
        # 如果是 local 或 ollama 模式，直接静默返回
        if SETTINGS.get("llm", {}).get("er_type", "local") != "vllm":
            return

        with self.lock:
            self.active_tasks -= 1
            if self.active_tasks <= 0:
                self.active_tasks = 0
                print_log("实体识别任务已完成，正在关闭 vLLM 释放显存...")
                self._stop_vllm()

    def _start_vllm(self):
        if self.process is not None: return
            
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model_path,
            "--served-model-name", self.model_name,
            "--port", str(self.port),
            "--max-model-len", "8192",
            "--gpu-memory-utilization", str(self.gpu_memory_utilization)
        ]
        
        vllm_log_path = LOG_DIR / "vllm_engine.log"
        self.vllm_log_file = open(vllm_log_path, "w")
        
        print_log(f"正在拉起 vLLM 进程... 日志写入: {vllm_log_path}")

        # 清洗环境变量，防止PyInstaller污染宿主机的 Python 环境
        clean_env = os.environ.copy()
        # 移除 PyInstaller 特有的环境变量
        clean_env.pop("LD_LIBRARY_PATH", None)
        clean_env.pop("PYTHONPATH", None)
        clean_env.pop("PYTHONHOME", None)
        # 将清洗后的干净环境传给宿主机的Python
        self.process = subprocess.Popen(
            cmd, 
            stdout=self.vllm_log_file, 
            stderr=subprocess.STDOUT,
            env=clean_env  
        )
        
        print_log("正在等待大模型加载至显存，请稍候(通常需要15-30秒)...")
        # 轮询探测接口直到 HTTP 200 返回，确保模型完全准备好接客
        for _ in range(60): 
            try:
                resp = requests.get(self.health_url, timeout=2)
                if resp.status_code == 200:
                    print_log("vLLM 模型加载完毕，API 已就绪！")
                    return
            except requests.exceptions.ConnectionError:
                pass
            time.sleep(2)
            
        print_log("vLLM 启动超时，后续 LLM 调用可能会失败！")

    def _stop_vllm(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill() 
            self.process = None
            if hasattr(self, 'vllm_log_file') and not self.vllm_log_file.closed:
                self.vllm_log_file.close()
            print_log(" vLLM 进程已终止，显存已完全释放。")

vllm_manager = VllmResourceManager()

# ================= FastAPI 应用 =================
app = FastAPI(title="Knowledge Graph Pipeline API")
INSTANCE_ID = uuid.uuid4().hex
SUBMIT_LOCK = threading.Lock()


@app.on_event("startup")
def mark_previous_tasks_interrupted():
    # 此服务为单进程部署；启动完成前标记前一进程遗留任务，绝不自动重跑。
    query = {"query": {"terms": {"status": list(ACTIVE_STATUSES)}}}
    for hit in scan(es_client, index=TASK_INDEX, query=query):
        data = hit['_source']
        if data.get('instance_id') != INSTANCE_ID:
            es_client.update(index=TASK_INDEX, id=hit['_id'], doc={
                'status': 'interrupted',
                'error': '构建服务已重启，原后台任务终止；可以使用原文件和中间结果恢复。',
                'interrupted_epoch': time.time(),
            }, refresh=True)


def assert_document_idle(document_name):
    result = es_client.search(index=TASK_INDEX, query={'bool': {'filter': [
        {'term': {'document_name': document_name}},
        {'terms': {'status': list(ACTIVE_STATUSES)}},
    ]}}, size=1)
    if result['hits']['hits']:
        raise HTTPException(409, '该文档已有活动任务，请继续查询，不能重复提交')


@app.post('/resume_pipeline/{old_task_id}')
async def resume_pipeline(old_task_id: str, source_sha256: str, background_tasks: BackgroundTasks):
    with SUBMIT_LOCK:
        if not es_client.exists(index=TASK_INDEX, id=old_task_id):
            raise HTTPException(404, '原任务不存在')
        old = es_client.get(index=TASK_INDEX, id=old_task_id)['_source']
        if old.get('status') != 'interrupted':
            raise HTTPException(409, '只有已确认 interrupted 的任务可以恢复')
        name = old['document_name']
        assert_document_idle(name)
        path = UPLOAD_DIR / name
        if not path.is_file():
            raise HTTPException(409, '原上传文件不存在，无法自动恢复')
        if hashlib.sha256(path.read_bytes()).hexdigest() != source_sha256:
            raise HTTPException(409, '源文件与原上传文件不一致，拒绝复用旧中间结果')
        task_id = f'task_{uuid.uuid4().hex[:8]}'
        es_client.index(index=TASK_INDEX, id=task_id, document={
            'task_id': task_id, 'document_name': name, 'status': 'queued',
            'instance_id': INSTANCE_ID, 'resumed_from': old_task_id,
            'start_time': datetime.now().isoformat(), 'heartbeat_epoch': time.time(),
            'progress_epoch': time.time(), 'stage': 'queued', 'chunk_log': '',
            'log_path': str(LOG_DIR / f'{task_id}.log'),
        }, refresh=True)
        background_tasks.add_task(execute_pipeline_in_thread, task_id, str(path))
        return {'task_id': task_id, 'document_name': name, 'resumed_from': old_task_id}

def execute_pipeline_in_thread(task_id: str, file_path: str):
    log_file = LOG_DIR / f"{task_id}.log"
    print_log(f" 后台任务开始执行 | Task ID: {task_id} | 文件: {file_path}")
    
    start_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    update_es_task_log(task_id, {
        "status": "running", "instance_id": INSTANCE_ID,
        "heartbeat_epoch": time.time(), "progress_epoch": time.time(), "stage": "initializing",
        "start_time": datetime.now().isoformat(),
        "current_step_log": f"[{start_time_str}] Task has been received. Starting environment setup..."
    })

    # ==================== 申请 vLLM 资源 (非vLLM模式会静默穿透) ====================
    try:
        with TaskHeartbeat(es_client, TASK_INDEX, task_id, OUTPUT_DIR, Path(file_path).name), open(log_file, "w", encoding="utf-8") as f_log:
            with contextlib.redirect_stdout(f_log), contextlib.redirect_stderr(f_log):
                try:
                    vllm_manager.acquire()
                    pipeline_manager.run_pipeline_flow(
                        input_path_str=file_path, 
                        output_dir_str=str(OUTPUT_DIR),
                        task_id=task_id,
                        update_fn=update_es_task_log
                    )
                    update_es_task_log(task_id, {"status": "success", "stage": "complete", "finished_epoch": time.time()})
                    print_log(f" 后台任务执行成功 | Task ID: {task_id}")
                except Exception as e:
                    error_trace = traceback.format_exc()
                    print_log(f" Pipeline 崩溃 | Task ID: {task_id} | 错误: {error_trace}")
                    update_es_task_log(task_id, {"status": "failed", "error": str(e), "finished_epoch": time.time()})
    finally:
        # ==================== 释放 vLLM 资源 (非vLLM模式会静默穿透) ====================
        vllm_manager.release()

@app.post("/upload_pipeline/")
async def trigger_pipeline(
    background_tasks: BackgroundTasks, 
    file: UploadFile = File(...)
):
    filename_identity = file.filename
    if not filename_identity or Path(filename_identity).name != filename_identity:
        raise HTTPException(400, '文件名必须是不含路径的普通文件名')
    assert_document_idle(filename_identity)
    task_id = f"task_{uuid.uuid4().hex[:8]}"  
    save_path = UPLOAD_DIR / filename_identity
    
    print_log(f" 收到文件上传请求 | 文件名: {filename_identity} | 生成 Task ID: {task_id}")

    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        print_log(f" 文件保存成功 | 路径: {save_path}")
    except Exception as e:
        print_log(f" 文件保存失败 | 错误: {str(e)}")
        return {"error": f"File save failed: {str(e)}"}
    
    init_msg = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Task received. Environment initializing..."
    update_es_task_log(task_id, {
        "task_id": task_id,
        "document_name": filename_identity,
        "status": "queued",
        "instance_id": INSTANCE_ID, "start_time": datetime.now().isoformat(),
        "heartbeat_epoch": time.time(), "progress_epoch": time.time(), "stage": "queued",
        "chunk_log": init_msg, 
        "log_path": str(LOG_DIR / f"{task_id}.log")
    })

    background_tasks.add_task(execute_pipeline_in_thread, task_id, str(save_path))
    print_log(f" 任务已加入后台队列 | Task ID: {task_id}")
    
    return {
        "task_id": task_id, 
        "document_name": filename_identity
    }

@app.get("/parse_status/")
async def parse_status(document_name: str, task_id: str = None):
    print_log(f" 收到状态查询请求 | 文档名: {document_name}")
    query = {
        "query": {
            "bool": {
                "should": [
                    {"term": {"document_name": document_name}},
                    {"term": {"document_name.keyword": document_name}}
                ],
                "minimum_should_match": 1
            }
        },
        "sort": [{"start_time": {"order": "desc"}}]
    }
    
    try:
        if task_id:
            hits = [es_client.get(index=TASK_INDEX, id=task_id)] if es_client.exists(index=TASK_INDEX, id=task_id) else []
            if hits and hits[0]['_source'].get('document_name') != document_name:
                raise HTTPException(400, '任务编号与文档名不匹配')
        else:
            res = es_client.search(index=TASK_INDEX, body=query, size=1)
            hits = res['hits']['hits']
        if not hits:
            print_log(f" 状态查询: 未找到文档记录 | 文档名: {document_name}")
            return {"code": 1, "message": "Document not found", "data": None}
        
        task_data = hits[0]['_source']
        stage = task_data.get('stage', 'unknown')
        if stage == 'unknown':
            for line in task_data.get('chunk_log', '').splitlines():
                if ': Start to process.' in line:
                    stage = line.split(']')[-1].split(':')[0].strip()
        progress = {k: task_data.get(k, 0) for k in ('completed_chunks', 'total_chunks')}
        if task_data['status'] == 'interrupted':
            progress = progress_snapshot(OUTPUT_DIR, document_name, stage)
        return {
            "code": 0,
            "message": "success",
            "data": {
                "chunk_log": task_data.get("chunk_log", ""),   
                "chunk_status": task_data["status"],
                "task_id": task_data['task_id'], "stage": stage, **progress,
                "heartbeat_epoch": task_data.get('heartbeat_epoch'),
                "progress_epoch": task_data.get('progress_epoch'),
                "error": task_data.get('error', ''),
                "resume_allowed": task_data['status'] == 'interrupted',
            }
        }
    except Exception as e:
        print_log(f" 状态查询发生异常 | 错误: {str(e)}")
        return {"code": 500, "message": f"Server Error: {str(e)}", "data": None}

@app.delete("/clean_document/")
async def clean_document_resources(keyword: str):
    print_log(f"收到清理资源请求 | 关键字: '{keyword}'")
    try:
        cleaner = clean_data.Cleaner()
        cleaner.clean_neo4j_by_keyword(keyword)
        print_log(f"Neo4j 清理完成 | 关键字: '{keyword}'")
        cleaner.clean_es_by_keyword(keyword)
        print_log(f"ES 向量数据清理完成 | 关键字: '{keyword}'")
        
        try:
            query = {"query": {"wildcard": {"document_name": f"*{keyword}*"}}}
            es_client.delete_by_query(index=TASK_INDEX, body=query, ignore_unavailable=True)
            print_log(f"ES 任务日志清理完成 | 关键字: '{keyword}'")
        except Exception as e:
            print_log(f"清理任务日志表失败: {e}")

        # ================= 4. 删除中间文件 =================
        print_log(f"开始精确清理本地中间文件 | UUID: '{keyword}'")

        clean_name = keyword
        output_dir = Path(OUTPUT_DIR)

        files_to_delete = [
            output_dir / f"chunks_{clean_name}.json",
            output_dir / f"entities_raw_{clean_name}.json",
            output_dir / f"entities_merged_{clean_name}.json",
            output_dir / f"entities_{clean_name}.csv",
            output_dir / f"entities_with_system_{clean_name}.csv",
            output_dir / f"relations_{clean_name}.json",
            output_dir / f"relations_{clean_name}.csv",
        ]

        vector_dir = output_dir / f"vectors_{clean_name}"

        # 删除文件
        for f in files_to_delete:
            try:
                if f.exists():
                    f.unlink()
                    print_log(f"已删除文件: {f}")
            except Exception as e:
                print_log(f"删除失败: {f} | 错误: {e}")

        # 删除向量目录
        try:
            if vector_dir.exists():
                shutil.rmtree(vector_dir)
                print_log(f"已删除目录: {vector_dir}")
        except Exception as e:
            print_log(f"删除目录失败: {vector_dir} | 错误: {e}")
        

        return {"code": 0, "message": f"Successfully cleaned all resources (Neo4j + ES + Files) for keyword: '{keyword}'"}
    except Exception as e:
        print_log(f"清理资源失败 | 关键字: '{keyword}' | 错误: {str(e)}")
        return {"code": 500, "message": f"Clean failed: {str(e)}"}
    finally:
        if 'cleaner' in locals():
            cleaner.close()

if __name__ == "__main__":
    import uvicorn
    # 这里直接复用顶部加载并路由好的 SETTINGS
    
    er_conf = SETTINGS.get("servers", {}).get("er_server", {})
    host = er_conf.get("host", "0.0.0.0")
    port = int(er_conf.get("port", 30007))
    
    print_log(f"正在启动 实体识别系统 (ER_Server) 运行在 {host}:{port}")
    
    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["access"]["fmt"] = "[%(asctime)s] %(levelprefix)s %(client_addr)s - \"%(request_line)s\" %(status_code)s"
    log_config["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    log_config["formatters"]["default"]["fmt"] = "[%(asctime)s] %(levelprefix)s %(message)s"
    log_config["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"

    uvicorn.run(app, host=host, port=port, log_config=log_config)
