
from __future__ import annotations
from threading import Thread, Lock
from datetime import datetime
import traceback, uuid

TASKS = {}
LOCK = Lock()

def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def create_task(title: str, target, *args, **kwargs) -> str:
    task_id = uuid.uuid4().hex[:12]
    with LOCK:
        TASKS[task_id] = {'task_id': task_id, 'title': title, 'state': 'queued', 'progress': 0,
                          'message': 'Queued', 'logs': [{'time': now(), 'message': 'Queued'}],
                          'run_id': None, 'result_url': None, 'error': None, 'created_at': now(), 'updated_at': now()}
    def update(progress=None, message=None, state=None, run_id=None, result_url=None):
        with LOCK:
            t = TASKS[task_id]
            if progress is not None: t['progress'] = int(max(0, min(100, progress)))
            if message is not None:
                t['message'] = message
                t.setdefault('logs', []).append({'time': now(), 'message': message})
            if state is not None: t['state'] = state
            if run_id is not None: t['run_id'] = run_id
            if result_url is not None: t['result_url'] = result_url
            t['updated_at'] = now()
    def worker():
        try:
            update(1, 'Worker started', 'running')
            payload = target(update, *args, **kwargs)
            update(100, 'Completed', 'completed', payload.get('run_id'), payload.get('result_url'))
        except Exception as e:
            tb = traceback.format_exc()
            print(tb)
            with LOCK:
                t = TASKS[task_id]
                t['state'] = 'failed'; t['progress'] = 100; t['message'] = f'Failed: {e}'; t['error'] = tb
                t.setdefault('logs', []).append({'time': now(), 'message': f'Failed: {e}'})
                t['updated_at'] = now()
    Thread(target=worker, daemon=True).start()
    return task_id

def snapshot(task_id: str) -> dict | None:
    with LOCK:
        t = TASKS.get(task_id)
        return dict(t) if t else None
