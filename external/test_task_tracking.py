import ast
import asyncio
import hashlib
import tempfile
import threading
import unittest
import uuid
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

from fastapi import HTTPException, BackgroundTasks
from task_tracking import progress_snapshot, ACTIVE_STATUSES, TaskHeartbeat


class TrackingTest(unittest.TestCase):
    def test_heartbeat_does_not_confuse_liveness_with_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'chunks_demo.json').write_text('[{}, {}]')
            (root / 'relations_demo.json').write_text('{"chunk_id":0}\n')
            client = Mock()
            client.get.return_value = {'_source': {'stage': 'extract_relations'}}
            heartbeat = TaskHeartbeat(client, 'test', 'task', root, 'demo.md')
            heartbeat.tick()
            first = client.update.call_args.kwargs['doc']
            self.assertEqual(first['completed_chunks'], 1)
            self.assertIn('progress_epoch', first)
            heartbeat.tick()
            second = client.update.call_args.kwargs['doc']
            self.assertIn('heartbeat_epoch', second)
            self.assertNotIn('progress_epoch', second)

    def test_snapshot_handles_zero_and_incomplete_trailing_line(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'chunks_demo.json').write_text('[{}, {}, {}]')
            (root / 'relations_demo.json').write_text('{"chunk_id":0}\n{"chunk_id":1}\n{"chunk_id":')
            self.assertEqual(progress_snapshot(root, 'demo.md', 'extract_relations'),
                             {'completed_chunks': 2, 'total_chunks': 3})

    def environment(self, root):
        # 仅编译受测函数，避免导入 api_server 连接真实 ES 或创建任务索引。
        tree = ast.parse(Path(__file__).with_name('api_server.py').read_text())
        selected = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
                'mark_previous_tasks_interrupted', 'assert_document_idle', 'resume_pipeline'}:
                node.decorator_list = []
                selected.append(node)
        env = dict(es_client=Mock(), scan=Mock(), TASK_INDEX='test', INSTANCE_ID='new',
                   SUBMIT_LOCK=threading.Lock(), ACTIVE_STATUSES=ACTIVE_STATUSES, time=time,
                   uuid=uuid, datetime=datetime, hashlib=hashlib, HTTPException=HTTPException,
                   BackgroundTasks=BackgroundTasks, UPLOAD_DIR=root, LOG_DIR=root,
                   execute_pipeline_in_thread=Mock())
        exec(compile(ast.Module(body=selected, type_ignores=[]), '<isolated_api>', 'exec'), env)
        return env

    def test_startup_marks_only_previous_instance(self):
        env = self.environment(Path('.'))
        env['scan'].return_value = [
            {'_id': 'old', '_source': {'status': 'processing'}},
            {'_id': 'current', '_source': {'instance_id': 'new', 'status': 'running'}}]
        env['mark_previous_tasks_interrupted']()
        self.assertEqual(env['es_client'].update.call_count, 1)
        self.assertEqual(env['es_client'].update.call_args.kwargs['doc']['status'], 'interrupted')

    def test_resume_verifies_content_and_guards_active_document(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'demo.md'
            path.write_text('demo')
            env = self.environment(root)
            client = env['es_client']
            client.exists.return_value = True
            client.get.return_value = {'_source': {'status': 'interrupted', 'document_name': 'demo.md'}}
            client.search.return_value = {'hits': {'hits': []}}
            with self.assertRaises(HTTPException):
                asyncio.run(env['resume_pipeline']('old', 'wrong', BackgroundTasks()))
            client.index.assert_not_called()
            tasks = BackgroundTasks()
            result = asyncio.run(env['resume_pipeline']('old', hashlib.sha256(path.read_bytes()).hexdigest(), tasks))
            self.assertEqual(result['resumed_from'], 'old')
            self.assertEqual(len(tasks.tasks), 1)
            client.search.return_value = {'hits': {'hits': [{'_id': result['task_id']}]}}
            with self.assertRaises(HTTPException):
                asyncio.run(env['resume_pipeline']('old', hashlib.sha256(path.read_bytes()).hexdigest(), BackgroundTasks()))
            self.assertEqual(client.index.call_count, 1)


if __name__ == '__main__':
    unittest.main()
