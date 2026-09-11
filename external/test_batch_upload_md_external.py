import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
import batch_upload_md_external as batch


def response(status):
    reply = Mock()
    reply.json.return_value = {'code': 0, 'data': {'chunk_status': status}}
    return reply


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / '资料.md'
        self.file.write_text('测试', encoding='utf-8')
        self.record = {'status': 'new', 'document_name': batch.document_name(self.file)}
        self.session = Mock()
        self.persist = Mock()

    def run_file(self, **kwargs):
        return batch.process_file(self.file, self.record, self.session, 'http://unused', self.persist,
                                  self.root, 0.001, 0.001, **kwargs)

    def test_success_requires_poll_and_repeat_skips_upload(self):
        reply = Mock()
        reply.json.return_value = {'task_id': 'task_test', 'document_name': self.record['document_name']}
        self.session.post.return_value = reply
        self.session.get.return_value = response('success')
        self.run_file()
        self.assertEqual(self.record['status'], 'success')
        self.run_file()
        self.assertEqual(self.session.post.call_count, 1)

    def test_uncertain_upload_stops_and_resume_only_polls(self):
        self.session.post.side_effect = requests.Timeout('test timeout')
        with self.assertRaises(batch.PauseBatch):
            self.run_file()
        self.assertEqual(self.record['status'], 'uncertain')
        self.session.get.return_value = response('success')
        self.run_file()
        self.assertEqual(self.session.post.call_count, 1)
        self.assertEqual(self.record['status'], 'success')

    def test_wait_timeout_preserves_pending(self):
        self.record['status'] = 'running'
        reply = response('running')
        reply.json.return_value['data']['progress_epoch'] = batch.time.time() - 2000
        self.session.get.return_value = reply
        with self.assertRaises(batch.PauseBatch):
            self.run_file()
        self.assertEqual(self.record['status'], 'stalled')
        self.session.post.assert_not_called()

    def test_interrupted_pauses_without_opt_in(self):
        self.record.update(status='waiting', task_id='old', sha256=batch.fingerprint(self.file))
        reply = response('interrupted')
        reply.json.return_value['data'].update(resume_allowed=True, task_id='old')
        self.session.get.return_value = reply
        with self.assertRaises(batch.PauseBatch):
            self.run_file()
        self.assertEqual(self.record['status'], 'interrupted')
        self.session.post.assert_not_called()

    def test_interrupted_resumes_without_upload(self):
        self.record.update(status='waiting', task_id='old', sha256=batch.fingerprint(self.file))
        reply = response('interrupted')
        reply.json.return_value['data'].update(resume_allowed=True, task_id='old')
        self.session.get.side_effect = [reply, response('success')]
        resumed = Mock()
        resumed.json.return_value = {'task_id': 'new', 'document_name': self.record['document_name']}
        self.session.post.return_value = resumed
        self.run_file(resume_interrupted=True)
        self.assertEqual(self.record['status'], 'success')
        self.assertEqual(self.session.post.call_count, 1)
        self.assertTrue(self.session.post.call_args.args[0].endswith('/resume_pipeline/old'))
        self.assertNotIn('files', self.session.post.call_args.kwargs)

    def test_interrupted_changed_source_is_not_resumed(self):
        self.record.update(status='waiting', task_id='old', sha256='changed')
        reply = response('interrupted')
        reply.json.return_value['data'].update(resume_allowed=True, task_id='old')
        self.session.get.return_value = reply
        with self.assertRaises(batch.PauseBatch):
            self.run_file(resume_interrupted=True)
        self.session.post.assert_not_called()

    def test_disconnect_pauses_early(self):
        self.record.update(status='running', task_id='old')
        self.session.get.side_effect = requests.ConnectionError('offline')
        with self.assertRaises(batch.PauseBatch):
            self.run_file(connection_timeout=0.001)
        self.assertEqual(self.record['status'], 'waiting')
        self.session.post.assert_not_called()

    def test_failed_not_reuploaded_without_flag(self):
        self.record['status'] = 'failed'
        self.run_file()
        self.session.post.assert_not_called()

    def test_dry_run_has_no_network_or_state_writes(self):
        out = self.root / 'absent'
        with patch.object(batch.requests, 'Session', side_effect=AssertionError('network forbidden')):
            self.assertEqual(batch.main(['--md-dir', str(self.root), '--base-dir', str(out), '--dry-run']), 0)
        self.assertFalse(out.exists())

    def test_discovers_only_md_and_names_are_stable(self):
        (self.root / 'skip.meta').write_text('{}')
        nested = self.root / '子目录'
        nested.mkdir()
        other = nested / self.file.name
        other.write_text('其他资料')
        self.assertEqual(len(batch.discover(self.root)), 2)
        self.assertEqual(batch.document_name(self.file), batch.document_name(self.file))
        self.assertNotEqual(batch.document_name(self.file), batch.document_name(other))


if __name__ == '__main__':
    unittest.main()
