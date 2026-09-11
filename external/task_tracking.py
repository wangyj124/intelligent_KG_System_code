"""任务心跳与持久化中间结果进度；不依据心跳超时重复执行任务。"""
import json
import threading
import time
from pathlib import Path


ACTIVE_STATUSES = ('queued', 'processing', 'running')


def progress_snapshot(output_dir, document_name, stage):
    root = Path(output_dir)
    stem = Path(document_name).stem
    total = 0
    chunks = root / f'chunks_{stem}.json'
    if chunks.exists():
        total = len(json.loads(chunks.read_text(encoding='utf-8')))
    completed = 0
    prefix = {'extract_entities': 'entities_raw', 'extract_relations': 'relations'}.get(stage)
    if prefix:
        path = root / f'{prefix}_{stem}.json'
        if path.exists():
            ids = set()
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    try:
                        ids.add(json.loads(line)['chunk_id'])
                    except (ValueError, KeyError):
                        pass  # 并发追加时最后一行可能尚未写完。
            completed = len(ids)
    return {'completed_chunks': completed, 'total_chunks': total}


class TaskHeartbeat:
    def __init__(self, client, index, task_id, output_dir, document_name, interval=30):
        self.client, self.index, self.task_id = client, index, task_id
        self.output_dir, self.document_name = output_dir, document_name
        self.interval = interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.last_progress = None

    def tick(self):
        data = self.client.get(index=self.index, id=self.task_id)['_source']
        stage = data.get('stage', 'initializing')
        progress = progress_snapshot(self.output_dir, self.document_name, stage)
        key = (stage, progress['completed_chunks'], progress['total_chunks'])
        patch = {'heartbeat_epoch': time.time(), **progress}
        if key != self.last_progress:
            patch['progress_epoch'] = time.time()
            self.last_progress = key
        self.client.update(index=self.index, id=self.task_id, doc=patch, retry_on_conflict=3)

    def run(self):
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception as exc:
                print(f'任务心跳更新失败：{type(exc).__name__}', flush=True)
            self.stop.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)
