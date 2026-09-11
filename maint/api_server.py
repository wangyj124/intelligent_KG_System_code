import os
import shutil
import uuid
import contextlib
import traceback
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, Query
from datetime import datetime
from elasticsearch import Elasticsearch
import logging

# 新增引入
import threading
import subprocess
import requests
import time
from urllib.parse import urlparse

from config_loader import SETTINGS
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


BASE_DIR = Path(".").resolve()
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
TASK_INDEX = "pipeline_tasks"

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

        self.model_path = SETTINGS["llm"]["local"]["model_path"]
        self.vllm_conf = SETTINGS["llm"].get("vllm", {})
        self.model_name = self.vllm_conf.get("model_name", "qwen2.5-14b")
        self.gpu_memory_utilization = self.vllm_conf.get("gpu_memory_utilization", 0.4)

        base_url = self.vllm_conf.get("base_url", "http://127.0.0.1:8005/v1")
        parsed_url = urlparse(base_url)
        self.port = parsed_url.port or 8005
        self.health_url = f"http://{parsed_url.hostname}:{self.port}/v1/models"

    def acquire(self):
        if SETTINGS.get("llm", {}).get("er_type", "local") != "vllm":
            return

        with self.lock:
            self.active_tasks += 1
            if self.active_tasks == 1:
                print_log("检测到任务，准备动态启动 vLLM 服务占用显存...")
                self._start_vllm()

    def release(self):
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

        clean_env = os.environ.copy()
        clean_env.pop("LD_LIBRARY_PATH", None)
        clean_env.pop("PYTHONPATH", None)
        clean_env.pop("PYTHONHOME", None)
        self.process = subprocess.Popen(
            cmd,
            stdout=self.vllm_log_file,
            stderr=subprocess.STDOUT,
            env=clean_env
        )

        print_log("正在等待大模型加载至显存，请稍候(通常需要15-30秒)...")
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
            print_log("vLLM 进程已终止，显存已完全释放。")


vllm_manager = VllmResourceManager()

# ================= FastAPI 应用 =================
app = FastAPI(title="Knowledge Graph Pipeline API")


def execute_pipeline_in_thread(task_id: str, file_path: str):
    """处理单个文件的核心逻辑"""
    log_file = LOG_DIR / f"{task_id}.log"
    print_log(f" 后台任务开始执行 | Task ID: {task_id} | 文件: {file_path}")

    start_time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    update_es_task_log(task_id, {
        "status": "processing",
        "start_time": datetime.now().isoformat(),
        "current_step_log": f"[{start_time_str}] Task has been received. Starting environment setup..."
    })

    vllm_manager.acquire()

    try:
        with open(log_file, "w", encoding="utf-8") as f_log:
            with contextlib.redirect_stdout(f_log), contextlib.redirect_stderr(f_log):
                try:
                    pipeline_manager.run_pipeline_flow(
                        input_path_str=file_path,
                        output_dir_str=str(OUTPUT_DIR),
                        task_id=task_id,
                        update_fn=update_es_task_log
                    )
                    update_es_task_log(task_id, {"status": "success"})
                    print_log(f" 后台任务执行成功 | Task ID: {task_id}")
                except Exception as e:
                    error_trace = traceback.format_exc()
                    print_log(f" Pipeline 崩溃 | Task ID: {task_id} | 错误: {error_trace}")
                    update_es_task_log(task_id, {"status": "failed"})
    finally:
        vllm_manager.release()


def execute_batch_in_thread(batch_id: str, files: list):
    """线性依次处理文件列表"""
    total = len(files)
    print_log(f"批次 {batch_id} 开始，共 {total} 个文件")

    for idx, file_path in enumerate(files, 1):
        filename = Path(file_path).name
        task_id = f"task_{uuid.uuid4().hex[:8]}"

        print_log(f"[{idx}/{total}] 开始处理: {filename} (task_id={task_id})")

        # 初始化 ES 任务记录
        init_msg = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Task received. Environment initializing..."
        update_es_task_log(task_id, {
            "task_id": task_id,
            "document_name": filename,
            "status": "queued",
            "chunk_log": init_msg,
            "log_path": str(LOG_DIR / f"{task_id}.log")
        })

        # 处理单个文件
        execute_pipeline_in_thread(task_id, file_path)

        print_log(f"[{idx}/{total}] 完成处理: {filename}")

    print_log(f"批次 {batch_id} 全部处理完成，共 {total} 个文件")


# ================= 路由 =================

@app.post("/upload_pipeline/")
async def trigger_pipeline(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...)
):
    """上传单个文件并处理"""
    filename_identity = file.filename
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
        "chunk_log": init_msg,
        "log_path": str(LOG_DIR / f"{task_id}.log")
    })

    background_tasks.add_task(execute_pipeline_in_thread, task_id, str(save_path))
    print_log(f" 任务已加入后台队列 | Task ID: {task_id}")

    return {
        "task_id": task_id,
        "document_name": filename_identity
    }


@app.post("/process_folder/")
async def process_folder(
        background_tasks: BackgroundTasks,
        folder_path: str = Query(..., description="要处理的文件夹绝对路径"),
        force_reprocess: bool = Query(False, description="是否强制重新处理已处理过的文件")
):
    """处理指定文件夹下的所有文档，线性依次执行，跳过已处理过的文件"""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        return {"code": 1, "message": f"文件夹不存在或不是目录: {folder_path}"}

    # 支持的文件类型
    supported_extensions = {".pdf", ".docx", ".doc", ".txt", ".md"}
    all_files = sorted([
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in supported_extensions
    ])

    if not all_files:
        return {"code": 1, "message": f"文件夹中没有可处理的文件（支持: {supported_extensions}）"}

    # 查询已成功处理过的文件名
    already_processed = set()
    if not force_reprocess:
        try:
            res = es_client.search(
                index=TASK_INDEX,
                body={
                    "query": {"term": {"status": "success"}},
                    "size": 10000,
                    "_source": ["document_name"]
                }
            )
            for hit in res["hits"]["hits"]:
                already_processed.add(hit["_source"].get("document_name", ""))
            print_log(f"查询到 {len(already_processed)} 个已处理文件")
        except Exception as e:
            print_log(f"查询已处理文件失败，将处理所有文件: {e}")

    # 分类
    pending_files = [f for f in all_files if f.name not in already_processed]
    skipped_files = [f.name for f in all_files if f.name in already_processed]

    print_log(f"文件夹: {folder_path}")
    print_log(f"   总文件数: {len(all_files)}")
    print_log(f"   跳过已处理: {len(skipped_files)}")
    print_log(f"   待处理: {len(pending_files)}")

    if skipped_files:
        print_log(f"   跳过列表: {skipped_files}")

    if not pending_files:
        return {
            "code": 0,
            "message": "所有文件均已处理过，无需重新处理",
            "skipped": skipped_files,
            "pending": []
        }

    batch_id = f"batch_{uuid.uuid4().hex[:8]}"

    background_tasks.add_task(
        execute_batch_in_thread,
        batch_id=batch_id,
        files=[str(f) for f in pending_files]
    )

    print_log(f"批次任务已启动 | Batch ID: {batch_id} | 待处理: {len(pending_files)} 个文件")

    return {
        "code": 0,
        "message": f"批次任务已启动，将线性依次处理 {len(pending_files)} 个文件",
        "batch_id": batch_id,
        "skipped": skipped_files,
        "pending": [f.name for f in pending_files]
    }


@app.get("/parse_status/")
async def parse_status(document_name: str):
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
        res = es_client.search(index=TASK_INDEX, body=query, size=1)
        hits = res['hits']['hits']
        if not hits:
            print_log(f" 状态查询: 未找到文档记录 | 文档名: {document_name}")
            return {"code": 1, "message": "Document not found", "data": None}

        task_data = hits[0]['_source']
        return {
            "code": 0,
            "message": "success",
            "data": {
                "chunk_log": task_data.get("chunk_log", ""),
                "chunk_status": task_data["status"]
            }
        }
    except Exception as e:
        print_log(f" 状态查询发生异常 | 错误: {str(e)}")
        return {"code": 500, "message": f"Server Error: {str(e)}", "data": None}


@app.delete("/clean_document/")
async def clean_document_resources(keyword: str):
    print_log(f" 收到清理资源请求 | 关键字: '{keyword}'")
    try:
        cleaner = clean_data.Cleaner()
        cleaner.clean_neo4j_by_keyword(keyword)
        print_log(f" Neo4j 清理完成 | 关键字: '{keyword}'")
        cleaner.clean_es_by_keyword(keyword)
        print_log(f" ES 向量数据清理完成 | 关键字: '{keyword}'")

        try:
            query = {"query": {"wildcard": {"document_name": f"*{keyword}*"}}}
            es_client.delete_by_query(index=TASK_INDEX, body=query, ignore_unavailable=True)
            print_log(f" ES 任务日志清理完成 | 关键字: '{keyword}'")
        except Exception as e:
            print_log(f" 清理任务日志表失败: {e}")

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
        print_log(f" 清理资源失败 | 关键字: '{keyword}' | 错误: {str(e)}")
        return {"code": 500, "message": f"Clean failed: {str(e)}"}
    finally:
        if 'cleaner' in locals():
            cleaner.close()


if __name__ == "__main__":
    import uvicorn
    from config_loader import SETTINGS

    er_conf = SETTINGS.get("servers", {}).get("er_server", {})
    host = er_conf.get("host", "0.0.0.0")
    port = int(er_conf.get("port", 30005))

    print_log(f"正在启动 实体识别系统 (ER_Server) 运行在 {host}:{port}")

    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["access"][
        "fmt"] = "[%(asctime)s] %(levelprefix)s %(client_addr)s - \"%(request_line)s\" %(status_code)s"
    log_config["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    log_config["formatters"]["default"]["fmt"] = "[%(asctime)s] %(levelprefix)s %(message)s"
    log_config["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"

    uvicorn.run(app, host=host, port=port, log_config=log_config)