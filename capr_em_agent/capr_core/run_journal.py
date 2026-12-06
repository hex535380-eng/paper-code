"""Crash-safe per-run event/status journal and cooperative cancellation.

A completed batch/round is persisted atomically.  An in-flight CUDA call cannot
be forcibly interrupted; cancellation is checked at safe stage boundaries.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def clean_json(value: Any):
    import math
    if value is None: return None
    try:
        import numpy as np
        import pandas as pd
        if value is pd.NA or value is pd.NaT: return None
        if isinstance(value, np.generic): value=value.item()
    except ImportError:
        pass
    if isinstance(value, float): return value if math.isfinite(value) else None
    if isinstance(value, (bool,int,str)): return value
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value, (tuple,list,set)): return [clean_json(v) for v in value]
    return str(value)


def atomic_json(path: Path, data: dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        temp.write_text(json.dumps(clean_json(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


class Cancelled(RuntimeError):
    pass


class RunJournal:
    def __init__(self, task_id: str, root: Path, cfg: dict | None=None, question: str | None=None):
        if not task_id or not all(c in '0123456789abcdef' for c in task_id) or len(task_id)>64:
            raise ValueError('Invalid task identifier')
        self.task_id=task_id
        self.directory=Path(root)/task_id
        self.directory.mkdir(parents=True,exist_ok=True)
        self._lock=threading.RLock()
        self.state_path=self.directory/'status.json'
        if self.state_path.exists():
            self.state=json.loads(self.state_path.read_text(encoding='utf-8'))
        else:
            self.state={'task_id':task_id,'status':'queued','phase':'queued','completed_units':0,
                        'raw_attempts':0,'valid_unique':0,'feasible':0,'last_error':None,
                        'config':clean_json(cfg or {}),'question':question or '',
                        'created_at':self._now(),'updated_at':self._now(),
                        'mode':(cfg or {}).get('execution_mode','fast')}
            atomic_json(self.state_path,self.state)
    @staticmethod
    def _now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
    def update(self,**changes):
        with self._lock:
            self.state.update(clean_json(changes));self.state['updated_at']=self._now()
            atomic_json(self.state_path,self.state)
            return dict(self.state)
    def event(self,phase: str,**fields):
        entry={'ts':self._now(),'phase':phase,**clean_json(fields)}
        with self._lock:
            with (self.directory/'events.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(entry,allow_nan=False,ensure_ascii=False)+'\n')
            if phase=='llm_round_review' and 'review' in fields:
                self.state['last_llm_review']=clean_json(fields['review'])
            self.update(phase=phase,**{k:v for k,v in fields.items() if k in ('completed_units','raw_attempts','valid_unique','feasible','generator','last_error','status')})
    def request_cancel(self):
        (self.directory/'cancel.request').touch()
        self.event('cancellation_requested')
    def is_cancelled(self): return (self.directory/'cancel.request').exists()
    def check_cancel(self):
        if self.is_cancelled(): raise Cancelled('Cancelled by user at a safe checkpoint')
    def clear_cancel(self):
        (self.directory/'cancel.request').unlink(missing_ok=True)
    def save_checkpoint(self,stage: str, payload: dict):
        atomic_json(self.directory/f'{stage}_checkpoint.json',payload)
        self.event('checkpoint_saved',checkpoint=stage,completed_units=int(payload.get('completed_units',0)))
    def load_checkpoint(self,stage: str):
        p=self.directory/f'{stage}_checkpoint.json'
        return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None
    @staticmethod
    def list_recent(root: Path,limit=30):
        ans=[]
        for f in sorted(Path(root).glob('*/status.json'), key=lambda p:p.stat().st_mtime,reverse=True)[:limit]:
            try: ans.append(json.loads(f.read_text(encoding='utf-8')))
            except Exception: continue
        return ans
