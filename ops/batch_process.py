"""
batch_process.py —— 批量文档上传与状态轮询模块（ops 专属）

职责：
    扫描指定目录下的所有支持格式文档，逐一上传至 pipeline API 服务，
    并通过轮询 parse_status 接口等待每个任务完成后再处理下一个（串行模式）。

输入（process_all_files）：
    无函数参数，所有配置通过模块顶部常量指定：
        DOC_DIR         (str)      : 存放待处理文档的目录路径
        BASE_URL        (str)      : pipeline API 服务基础地址，如 "http://127.0.0.1:30007"
        VALID_EXTENSIONS (set)     : 支持的文件后缀集合
        POLL_INTERVAL   (int)      : 轮询状态的间隔秒数

输出：
    无文件输出。通过 API 调用触发 pipeline_manager 处理每个文档，
    处理结果（Neo4j 节点/关系 + ES 向量）由 pipeline 内部写入数据库。

API 接口说明：
    上传接口：POST {BASE_URL}/upload_pipeline/
        请求体：multipart/form-data，file 字段为文档文件
        响应：JSON，包含任务 ID 或 error 字段

    状态查询接口：GET {BASE_URL}/parse_status/?document_name=<filename>
        响应：JSON，格式为：
        {
            "code": 0,
            "data": {
                "chunk_status": "queued" | "processing" | "success" | "failed"
            }
        }

处理流程（每个文件）：
    1. 以 multipart/form-data 方式 POST 文件到上传接口
    2. 循环轮询状态接口（间隔 POLL_INTERVAL 秒）
    3. chunk_status == "success" → 打印成功，处理下一个文件
    4. chunk_status == "failed"  → 打印失败，处理下一个文件（不中断批处理）
    5. 上传/查询发生网络异常 → 打印异常，继续重试轮询

二次开发提示：
    - 修改文档目录：调整 DOC_DIR 常量
    - 修改 API 地址：调整 BASE_URL 常量
    - 新增文件格式：在 VALID_EXTENSIONS 中添加后缀
    - 改为并行处理：将串行 for 循环改为 ThreadPoolExecutor（需确保 API 支持并发）
    - 调整轮询频率：修改 POLL_INTERVAL（当前 5 秒，过小会打满 API 接口）
"""

import os
import time
import requests
from pathlib import Path

# ================= 配置区域 =================
# 存放待处理文档的目录（绝对路径）
DOC_DIR = r"/home/yanhan/624/SR_ER/ops/doc"

# pipeline API 服务地址
BASE_URL = "http://127.0.0.1:30007"

# 支持的文件格式后缀（小写）
VALID_EXTENSIONS = {".md", ".docx", ".xlsx", ".xls", ".txt"}

# 每次查询状态的间隔时间（秒），防止高频请求打满 API
POLL_INTERVAL = 5
# ============================================


def process_all_files():
    """
    扫描 DOC_DIR 目录，对每个支持格式的文件依次执行上传 → 轮询等待，串行处理。

    处理顺序：
        按文件名字母序排序，保证多次运行顺序一致。

    上传步骤（步骤 A）：
        输入：本地文件（二进制流）
        输出：触发 pipeline 异步任务，返回任务状态入口

    轮询步骤（步骤 B）：
        输入：文件名（document_name 参数）
        输出：等待直到 chunk_status 变为 "success" 或 "failed"
              - "queued" / "processing"：静默等待，不打印
              - "success"：打印成功，跳出循环
              - "failed"：打印失败，跳出循环（不中断整体批处理）
              - 网络异常：打印异常信息，继续重试
    """
    target_dir = Path(DOC_DIR)

    if not target_dir.exists():
        print(f" 目录不存在: {DOC_DIR}")
        return

    # 扫描目录，过滤出支持格式的文件
    files_to_process = [
        f for f in target_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    ]

    # 按文件名排序，保证处理顺序稳定
    files_to_process.sort(key=lambda x: x.name)

    total_files = len(files_to_process)
    print(f" 扫描到 {total_files} 个待处理文件，准备开始串行处理...\n")

    for index, file_path in enumerate(files_to_process, 1):
        filename = file_path.name
        print(f" [{index}/{total_files}] 正在处理: {filename}")

        # ── 步骤 A：上传文件 ────────────────────────────────────
        upload_url = f"{BASE_URL}/upload_pipeline/"
        try:
            with open(file_path, 'rb') as f:
                # 构造 multipart/form-data 请求
                files = {'file': (filename, f)}
                resp = requests.post(upload_url, files=files)
                resp.raise_for_status()
                res_data = resp.json()

            if "error" in res_data:
                print(f"  上传失败: {res_data['error']}\n")
                continue

            print(f"  上传成功，任务已进入队列，开始监听状态...")

        except Exception as e:
            print(f"   上传请求发生异常: {e}\n")
            continue

        # ── 步骤 B：轮询等待任务完成 ────────────────────────────
        status_url = f"{BASE_URL}/parse_status/"
        while True:
            try:
                # 调用状态查询接口，传入文件名作为任务定位标识
                status_resp = requests.get(status_url, params={"document_name": filename})
                status_data = status_resp.json()

                if status_data.get("code") == 0:
                    current_status = status_data["data"]["chunk_status"]

                    if current_status == "success":
                        print(f"   知识图谱构建成功！\n")
                        break
                    elif current_status == "failed":
                        print(f"   任务处理失败，请检查服务端日志！\n")
                        break
                    else:
                        # queued / processing：静默等待，避免日志刷屏
                        pass
                else:
                    print(f"   状态查询异常: {status_data.get('message')}")

            except Exception as e:
                print(f"   状态查询网络异常，重试中... ({e})")

            # 暂停后重试，防止请求过于频繁
            time.sleep(POLL_INTERVAL)

    print(f" 所有 {total_files} 个文件已全部处理完毕！")


if __name__ == "__main__":
    process_all_files()
