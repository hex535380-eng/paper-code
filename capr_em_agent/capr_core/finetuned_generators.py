"""Persistent, inference-only RNN/VAE/Transformer models for daily CAPR design.

Different from the publication feedback loop: training is an EXPLICIT one-time
operation. Fast inference never fine-tunes and never changes any weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from capr_core.paths import (
    GENERATION_SUITE as SUITE,
    GENERATOR_MODELS_DIR as SAVED,
    PROJECT_ROOT,
)

if str(SUITE) not in sys.path:
    sys.path.insert(0, str(SUITE))

SOURCE = SUITE / 'data' / 'finetune' / 'emsmiles_canonical_nostereo_unique_1329.csv'
KINDS = ('rnn', 'vae', 'transformer')


def current_corpus():
    from multigen.common import load_smiles, canonical_nostereo
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Fine-tuning CSV missing: {SOURCE}')
    corpus = list(dict.fromkeys(c for s in load_smiles(SOURCE) if (c := canonical_nostereo(s))))
    if not corpus:
        raise RuntimeError('Fine-tuning corpus is empty after canonicalization')
    return corpus


def corpus_hash(corpus):
    return hashlib.sha256(('\n'.join(corpus)+'\n').encode('utf-8')).hexdigest()


def paths(kind):
    if kind not in KINDS: raise ValueError(f'Unknown generator: {kind}')
    d=SAVED/kind
    return d, d/('model.pth' if kind == 'rnn' else 'model.pt'), d/'metadata.json'


def _file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''): h.update(buf)
    return h.hexdigest()


def _atomic_torch_save(obj,path):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    try:
        torch.save(obj,temp)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_json(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    try:
        temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def get_metadata(kind,require_current=True):
    d,ckpt,meta_path=paths(kind)
    if not ckpt.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f'No saved fine-tuned {kind} checkpoint in {d}. '
            f'Run: python scripts/initialize.py --component generators --force')
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    if meta.get('kind')!=kind or meta.get('format')!='CAPR_FINETUNED_V1':
        raise RuntimeError(f'Invalid fine-tuned {kind} metadata')
    if require_current and meta.get('corpus_sha256')!=corpus_hash(current_corpus()):
        raise RuntimeError(
            f'{kind} checkpoint was trained on a different fine-tuning corpus. '
            'Do not silently reuse stale weights; explicitly retrain using '
            'scripts/initialize.py --component generators --force.')
    if meta.get('checkpoint_sha256')!=_file_sha(ckpt):
        raise RuntimeError(f'Corrupted or modified fine-tuned checkpoint: {ckpt}')
    if kind=='rnn':
        vocab=d/'vocabulary.json'
        if not vocab.exists() or meta.get('vocab_sha256')!=_file_sha(vocab):
            raise RuntimeError(f'Missing or modified RNN vocabulary: {vocab}')
    return meta


def train_once(kind, epochs=30, batch=64, seed=42, device=None, overwrite=False):
    """Explicit one-time train + save. Never runs from a fast-design API call."""
    if kind not in KINDS: raise ValueError(kind)
    import torch
    from multigen.common import seed_all
    from multigen.neural import fine_tune_from_cache, load_pretrain_cache
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    seed_all(int(seed))
    initial=current_corpus()
    d, ckpt, meta_path = paths(kind)
    if ckpt.exists() and not overwrite:
        m=get_metadata(kind)
        print(f'[REUSE] {kind}: {ckpt} (training already completed)')
        return m
    d.mkdir(parents=True,exist_ok=True)
    meta={'format':'CAPR_FINETUNED_V1','kind':kind,
          'corpus_sha256':corpus_hash(initial), 'source_csv':str(SOURCE.relative_to(PROJECT_ROOT)),
          'initial_unique':len(initial),'epochs':int(epochs),'batch_size':int(batch),'seed':int(seed),
          'torch_version':torch.__version__,'init_checkpoint':''}
    if kind=='rnn':
        from src.rnn.user_rnn_adapter import UserRNNAdapter
        adapter=UserRNNAdapter(allow_builtin_fallback=False)
        work=d/'training_run'
        result=adapter.finetune(initial, work, params={
            'epochs':int(epochs),'batch_size':int(batch), 'device':device})
        src=Path(result.checkpoint)
        vocab=Path(result.vocab) if result.vocab else None
        if not src.is_file() or vocab is None or not vocab.is_file():
            raise RuntimeError('RNN fine-tuning did not produce checkpoint and fixed vocabulary')
        target_vocab=d/'vocabulary.json'
        t_ckpt=ckpt.with_suffix(ckpt.suffix+'.partial')
        t_vocab=target_vocab.with_suffix('.json.partial')
        try:
            shutil.copy2(src,t_ckpt)
            shutil.copy2(vocab,t_vocab)
            os.replace(t_ckpt,ckpt)
            os.replace(t_vocab,target_vocab)
        finally:
            t_ckpt.unlink(missing_ok=True);t_vocab.unlink(missing_ok=True)
        meta.update({'init_checkpoint':'original RNN fixed-vocabulary checkpoint (see training_run log)',
                     'vocab_sha256':_file_sha(target_vocab),'training_mode':result.mode})
    else:
        candidates=sorted((SUITE/'cache').glob(f'{kind}_n*_ep*.pt'))
        if len(candidates)!=1:
            raise FileNotFoundError(f'Expected exactly one matching {kind} pretrain cache under generation_suite/cache; found {candidates}')
        source_cache=candidates[0]
        cache=load_pretrain_cache(source_cache,device='cpu')
        if cache['kind']!=kind:
            raise RuntimeError('Pretrain cache kind mismatch')
        missing=set(''.join(initial))-set(cache['chars'])
        if missing: raise RuntimeError(f'Pretrain vocabulary lacks {missing!r}')
        maxlen=int(cache['cfg'].maxlen)
        usable=[s for s in initial if 1<len(s)<=maxlen-2]
        if not usable: raise RuntimeError(f'No SMILES fit {kind} maxlen={maxlen}')
        print(f'[{kind}] fine-tune samples {len(usable)}/{len(initial)}; maxlen={maxlen}',flush=True)
        # n=0 deliberately avoids paying for unneeded generation at training time.
        _,hist,model,tok=fine_tune_from_cache(cache,initial,0,int(epochs),int(batch),device,1.0,int(seed),ft_lr=2e-4,top_k=0)
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        obj={'format':'CAPR_FINETUNED_V1','kind':kind,'config':asdict(cache['cfg']),
             'chars':list(tok.chars),'state_dict':state}
        _atomic_torch_save(obj,ckpt)
        del model,cache
        meta.update({'init_checkpoint':str(source_cache.relative_to(PROJECT_ROOT)),
                     'init_checkpoint_sha256':_file_sha(source_cache),
                     'actual_training_samples':len(usable), 'maxlen':maxlen,
                     'history_last_epoch':hist[-1] if hist else None})
    meta['checkpoint_sha256']=_file_sha(ckpt)
    _atomic_json(meta,meta_path)
    print(f'[SAVED] {kind}: {ckpt}',flush=True)
    return meta


class SavedGenerator:
    """Load weights once per task; reuse in-memory model over sampling batches."""
    def __init__(self,kind,device=None,seed=42,temperature=1.0,top_k=0):
        import torch
        self.kind=kind
        self.meta=get_metadata(kind)
        d,ckpt,_=paths(kind)
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.temperature=float(temperature)
        self.top_k=int(top_k)
        self.seed=int(seed)
        self.batch_index=0
        if kind=='rnn':
            self.ckpt=str(ckpt)
            self.vocab=str(d/'vocabulary.json')
            self.adapter=None
            self.model=None
        else:
            from multigen.neural import TransformerLM, SeqVAE, Tokens
            obj=torch.load(ckpt,map_location='cpu',weights_only=True)
            if obj.get('format')!='CAPR_FINETUNED_V1' or obj.get('kind')!=kind:
                raise RuntimeError(f'Unexpected saved {kind} format')
            cfg=obj['config']
            self.tok=Tokens.from_chars(obj['chars'])
            if kind=='vae':
                self.model=SeqVAE(len(obj['chars']),dim=cfg['dim'],zdim=cfg['zdim'],
                                  layers=cfg['layers'],dropout=cfg['dropout'])
            else:
                self.model=TransformerLM(len(obj['chars']),dim=cfg['dim'],heads=cfg['heads'],
                                          layers=cfg['layers'],maxlen=cfg['maxlen'],dropout=cfg['dropout'])
            self.model.load_state_dict(obj['state_dict'],strict=True)
            self.model.to(self.device).eval()
            self.maxlen=int(cfg['maxlen'])

    def sample(self,n):
        import torch
        self.batch_index+=1
        torch.manual_seed(self.seed+self.batch_index)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(self.seed+self.batch_index)
        if self.kind=='rnn':
            from src.rnn.user_rnn_adapter import UserRNNAdapter
            import tempfile
            if self.adapter is None: self.adapter=UserRNNAdapter(allow_builtin_fallback=False)
            # RNN sampling requires a call output directory, but does NOT retrain.
            with tempfile.TemporaryDirectory(prefix='capr_fast_rnn_') as temp:
                df=self.adapter.sample(self.ckpt,self.vocab,temp,params={
                    'sample_n':int(n),'device':self.device,'temperature':self.temperature})
                return df['SMILES'].fillna('').astype(str).tolist()
        from multigen.neural import sample_ar,sample_vae
        if self.kind=='vae':
            return sample_vae(self.model,self.tok,int(n),self.maxlen,self.device,self.temperature,self.top_k)
        return sample_ar(self.model,self.tok,int(n),self.maxlen,self.device,self.temperature,self.top_k)
