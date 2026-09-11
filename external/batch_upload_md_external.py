"""参考 er_ops_batch：顺序上传 Markdown、轮询状态、保存成功/失败及续跑记录。"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import requests


DEFAULT_INPUT = Path('/home/wangyejun/对外版知识库/已解析')


class PauseBatch(RuntimeError):
    """当前任务结果未确定，停止提交新任务，保留状态供下次继续查询。"""


def alert(log_dir, message):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}'
    print(line, flush=True)
    with (log_dir.parent / 'alerts.log').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def discover(folder, single=None):
    if single:
        files = [single.resolve()]
    else:
        if not folder.is_dir():
            raise ValueError(f'资料目录不存在：{folder}')
        files = sorted(p.resolve() for p in folder.rglob('*') if p.is_file() and p.suffix.lower() == '.md')
    if any(not p.is_file() or p.suffix.lower() != '.md' for p in files):
        raise ValueError('输入必须是已有 Markdown 文件')
    return files


def document_name(path):
    # 固定路径对应固定上传名，避免随机临时文件名导致重复入库。
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:20]
    stem = path.stem.encode('utf-8')[:120].decode('utf-8', errors='ignore')
    stem = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in stem)
    return f'external_{digest}_{stem}.md'


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_state(path, state):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_summary(folder, state):
    for status, filename in [('success', 'success.txt'), ('failed', 'failed.txt'), ('read_failed', 'read_failed.txt')]:
        selected = [name for name, item in state['files'].items() if item['status'] == status]
        (folder / filename).write_text(''.join(name + '\n' for name in selected), encoding='utf-8')
    with (folder / 'tasks.tsv').open('w', encoding='utf-8') as stream:
        stream.write('status\ttask_id\tdocument_name\torigin_file\n')
        for path, item in state['files'].items():
            stream.write('\t'.join(str(v).replace('\t', ' ').replace('\n', ' ') for v in
                                   [item['status'], item.get('task_id', ''), item['document_name'], path]) + '\n')


def process_file(path, record, session, base_url, persist, log_dir, interval, max_wait, retry_failed=False,
                 resume_interrupted=False, warn_after=600, stall_after=1200, connection_timeout=120):
    previous = record.get('status', 'new')
    if previous == 'success':
        print(f'已成功，跳过：{path}', flush=True)
        return
    if previous == 'failed' and not retry_failed:
        print(f'此前失败，使用 --retry-failed 才会重试：{path}', flush=True)
        return

    name = record['document_name']
    if previous in ('new', 'read_failed') or (previous == 'failed' and retry_failed):
        try:
            stream = path.open('rb')
        except OSError as exc:
            record.update(status='read_failed', error=str(exc))
            persist()
            return
        with stream:
            # 在 POST 前落盘。若网络断开或进程退出，下次先查结果，不能盲目重复 POST。
            record.update(status='submitting', error='')
            persist()
            try:
                response = session.post(base_url + '/upload_pipeline/',
                                        files={'file': (name, stream, 'text/markdown')}, timeout=(15, 600))
                response.raise_for_status()
                payload = response.json()
                if not payload.get('task_id') or payload.get('document_name') != name:
                    raise ValueError('上传响应缺少匹配的 task_id/document_name')
            except (requests.RequestException, ValueError) as exc:
                record.update(status='uncertain', error=str(exc))
                persist()
                raise PauseBatch('提交结果不确定，已保存状态；重新执行将只查询该文档，避免重复上传') from exc
        record.update(status='running', task_id=payload['task_id'])
        persist()
        print(f'已提交：{name}，任务 {payload["task_id"]}', flush=True)
    else:
        print(f'续接查询：{name}，不重复上传', flush=True)

    start = time.monotonic()
    disconnected_since = None
    failures = 0
    last_progress = start
    last_key = None
    warned = False
    while True:
        try:
            params = {'document_name': name}
            if record.get('task_id'):
                params['task_id'] = record['task_id']
            response = session.get(base_url + '/parse_status/', params=params, timeout=(10, 30))
            response.raise_for_status()
            payload = response.json()
            (log_dir / (name + '.status.json')).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            status = payload.get('data', {}).get('chunk_status') if payload.get('code') == 0 else None
            if status is None:
                raise ValueError('未查到任务或状态接口返回错误')
            data = payload['data']
            disconnected_since, failures = None, 0
            record['task_id'] = data.get('task_id') or record.get('task_id')
            record['last_server_status'] = status
            record['progress'] = {key: data.get(key) for key in ('stage', 'completed_chunks', 'total_chunks', 'heartbeat_epoch', 'progress_epoch')}
            save_state(log_dir.parent / 'status.json', {'document_name': name, 'task_id': record['task_id'],
                                                      'status': status, **record['progress'], 'updated_epoch': time.time()})
            if status == 'interrupted':
                record.update(status='interrupted', error=data.get('error', '原任务已中断'))
                persist()
                alert(log_dir, f'任务中断：{name}；{record["error"]}；可用 --resume-interrupted 恢复')
                if not resume_interrupted or not data.get('resume_allowed'):
                    raise PauseBatch('任务已中断，批次暂停；使用 --resume-interrupted 恢复')
                digest = fingerprint(path)
                if digest != record.get('sha256'):
                    raise PauseBatch('源文件指纹改变，拒绝恢复旧中间结果')
                try:
                    resumed = session.post(base_url + '/resume_pipeline/' + record['task_id'],
                                           params={'source_sha256': digest}, timeout=(10, 60))
                    resumed.raise_for_status()
                    result = resumed.json()
                    if not result.get('task_id') or result.get('document_name') != name:
                        raise ValueError('恢复响应缺少有效任务编号')
                except (requests.RequestException, ValueError) as exc:
                    # 恢复响应丢失时按文档查最新任务，不再重复调用恢复接口。
                    record.update(status='uncertain', task_id=None, error='恢复提交结果不确定')
                    persist()
                    raise PauseBatch('恢复结果不确定，已暂停；下次先查询最新任务') from exc
                record.update(status='running', task_id=result['task_id'], error='')
                persist()
                return process_file(path, record, session, base_url, persist, log_dir, interval, max_wait,
                                    resume_interrupted=False, warn_after=warn_after, stall_after=stall_after,
                                    connection_timeout=connection_timeout)
            if status in ('success', 'failed', 'error'):
                record.update(status='success' if status == 'success' else 'failed', error=data.get('error', ''))
                persist()
                if status != 'success':
                    alert(log_dir, f'任务失败：{name}；阶段 {data.get("stage")}；{record["error"]}')
                print(f'{record["status"]}：{path}', flush=True)
                return
            key = (data.get('stage'), data.get('completed_chunks'), data.get('total_chunks'))
            if key != last_key:
                last_progress, last_key, warned = time.monotonic(), key, False
            idle = max(0, time.time() - data['progress_epoch']) if data.get('progress_epoch') else time.monotonic() - last_progress
            heartbeat_age = max(0, time.time() - data['heartbeat_epoch']) if data.get('heartbeat_epoch') else 0
            print(f'任务 {record["task_id"]} | {name} | 阶段 {key[0]} | {key[1]}/{key[2]} | 距上次进度 {idle:.0f}s', flush=True)
            if idle >= warn_after and not warned:
                alert(log_dir, f'进度警告：{name} 已 {idle:.0f} 秒没有推进，仍在查询，尚未重传')
                warned = True
            if idle >= stall_after or heartbeat_age >= 120:
                record.update(status='stalled', error=f'无进度 {idle:.0f}s，心跳距今 {heartbeat_age:.0f}s；未自动重传')
                persist()
                alert(log_dir, record['error'])
                raise PauseBatch('任务疑似停滞，暂停批次；必须确认原任务中断后才能恢复')
        except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
            record['last_poll_error'] = str(exc)
            failures += 1
            if disconnected_since is None:
                disconnected_since = time.monotonic()
            if failures == 3:
                alert(log_dir, f'连续3次状态查询失败：{name}；{type(exc).__name__}')
            if time.monotonic() - disconnected_since >= connection_timeout:
                record.update(status='waiting', error='状态接口持续不可用，暂停批次，不重复上传')
                persist()
                alert(log_dir, record['error'])
                raise PauseBatch(record['error'])
        if time.monotonic() - start >= max_wait and time.monotonic() - last_progress >= 120:
            record.update(status='waiting', error='本次等待超时，服务器任务可能仍在运行')
            persist()
            raise PauseBatch('等待超时，停止提交后续文件；下次执行会继续查询当前任务')
        print(f'等待 {name}：{record.get("last_server_status", "连接重试")}', flush=True)
        time.sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description='External 已解析 Markdown 批量建图；不调用 MinerU')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--md-dir', type=Path, default=DEFAULT_INPUT)
    group.add_argument('--md-file', type=Path)
    parser.add_argument('--base-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--dataset-name', default='External')
    parser.add_argument('--port', type=int, default=30009, choices=[30009], help='固定 external 端口，避免写入旧领域')
    parser.add_argument('--status-interval', type=float, default=5)
    parser.add_argument('--max-wait', type=float, default=86400, help='单文件本次最大等待秒数；超时停止整个批次')
    parser.add_argument('--limit', type=int, help='只处理排序后的前 N 个文件')
    parser.add_argument('--retry-failed', action='store_true', help='重试服务已明确返回失败的任务')
    parser.add_argument('--resume-interrupted', action='store_true', help='仅恢复服务确认已中断且文件指纹一致的任务')
    parser.add_argument('--warn-after', type=float, default=600, help='无进度警告秒数')
    parser.add_argument('--stall-after', type=float, default=1200, help='无进度暂停秒数，不自动重传')
    parser.add_argument('--connection-timeout', type=float, default=120, help='状态接口持续故障暂停秒数')
    parser.add_argument('--dry-run', action='store_true', help='只扫描并预览；不联网、不创建状态或上传')
    args = parser.parse_args(argv)
    if args.status_interval <= 0 or args.max_wait <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error('时间与 limit 必须大于 0')
    if not 0 < args.warn_after < args.stall_after or args.connection_timeout <= 0:
        parser.error('需满足 0 < warn-after < stall-after，connection-timeout > 0')
    if args.dataset_name in ('', '.', '..') or '/' in args.dataset_name or '\\' in args.dataset_name:
        parser.error('dataset-name 必须是单个目录名')
    files = discover(args.md_dir, args.md_file)
    total = len(files)
    if args.limit:
        files = files[:args.limit]
    print(f'发现 {total} 个 Markdown，本次选择 {len(files)} 个；领域 external；端口 {args.port}', flush=True)
    if args.dry_run:
        for path in files[:10]:
            print(f'{path} -> {document_name(path)}')
        print('仅预览，没有网络调用、上传或状态写入。')
        return 0

    args.base_dir.mkdir(parents=True, exist_ok=True)
    with (args.base_dir / '.external_batch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PauseBatch('已有 External 批处理运行，请勿重复启动')
        folder = args.base_dir / args.dataset_name / 'build'
        folder.mkdir(parents=True, exist_ok=True)
        log_dir = folder / 'logs'
        log_dir.mkdir(exist_ok=True)
        state_path = folder / 'state.json'
        base_url = f'http://127.0.0.1:{args.port}'
        state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'base_url': base_url, 'files': {}}
        if state.get('base_url') != base_url:
            raise ValueError('续跑记录的服务地址不匹配')

        def persist():
            save_state(state_path, state)
            write_summary(folder, state)

        session = requests.Session()
        session.trust_env = False
        response = session.get(base_url + '/openapi.json', timeout=(10, 15))
        response.raise_for_status()
        if not {'/upload_pipeline/', '/parse_status/'}.issubset(response.json().get('paths', {})):
            raise ValueError('构建服务缺少上传或进度接口')
        # 上次未确定的任务优先处理，即使本次 limit 或输入目录发生变化。
        pending = [Path(p) for p, item in state['files'].items() if item['status'] in ('submitting', 'uncertain', 'running', 'waiting', 'interrupted', 'stalled')]
        ordered = list(dict.fromkeys(pending + files))
        (folder / 'all_md_files.txt').write_text(''.join(str(p) + '\n' for p in ordered), encoding='utf-8')
        for path in ordered:
            key = str(path)
            record = state['files'].get(key)
            if record and record['status'] in ('submitting', 'uncertain', 'running', 'waiting', 'interrupted', 'stalled'):
                # 已提交后恢复不依赖源文件仍然存在；先等服务器结束。
                process_file(path, record, session, base_url, persist, log_dir, args.status_interval, args.max_wait,
                             resume_interrupted=args.resume_interrupted, warn_after=args.warn_after,
                             stall_after=args.stall_after, connection_timeout=args.connection_timeout)
                continue
            try:
                digest = fingerprint(path)
            except OSError as exc:
                state['files'][key] = {'status': 'read_failed', 'document_name': document_name(path), 'error': str(exc)}
                persist()
                continue
            if record and record.get('sha256') and record['sha256'] != digest:
                raise PauseBatch(f'源文件内容已变化：{path}；请先确认旧文档处理/清理结果，脚本不自动覆盖已有知识')
            if not record:
                record = {'status': 'new', 'document_name': document_name(path), 'sha256': digest}
                state['files'][key] = record
            else:
                record['sha256'] = digest
            process_file(path, record, session, base_url, persist, log_dir, args.status_interval, args.max_wait, args.retry_failed,
                         resume_interrupted=args.resume_interrupted, warn_after=args.warn_after,
                         stall_after=args.stall_after, connection_timeout=args.connection_timeout)
        persist()
        counts = {status: sum(item['status'] == status for item in state['files'].values()) for status in ('success', 'failed', 'read_failed')}
        print(f'批处理结束：{counts}；记录目录：{folder}', flush=True)
        return 1 if counts['failed'] or counts['read_failed'] else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('已停止客户端；服务器已接收的任务可能仍在运行，下次执行将续接查询。', file=sys.stderr)
        sys.exit(130)
    except (PauseBatch, ValueError, OSError, requests.RequestException) as exc:
        print(f'批次停止：{exc}', file=sys.stderr)
        sys.exit(2)
