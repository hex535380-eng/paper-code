
from __future__ import annotations
from pathlib import Path
import json, random
import numpy as np
import pandas as pd
from src.molecule_utils import canonicalize_smiles

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    torch = None; nn = None; TORCH_AVAILABLE = False

SPECIALS = ['<pad>','<bos>','<eos>']

class Vocabulary:
    def __init__(self, chars=None):
        self.chars = list(SPECIALS) + sorted([c for c in set(chars or []) if c not in SPECIALS])
        self.stoi = {c:i for i,c in enumerate(self.chars)}
        self.itos = {i:c for c,i in self.stoi.items()}
    def encode(self, s):
        return [self.stoi['<bos>']] + [self.stoi.get(c, self.stoi['<pad>']) for c in str(s)] + [self.stoi['<eos>']]
    def decode(self, ids):
        out=[]
        for i in ids:
            c=self.itos.get(int(i),'')
            if c in ['<bos>','<pad>']: continue
            if c=='<eos>': break
            out.append(c)
        return ''.join(out)
    def save(self, path):
        Path(path).write_text(json.dumps({'chars': self.chars}, indent=2), encoding='utf-8')
    @classmethod
    def load(cls, path):
        obj=json.loads(Path(path).read_text(encoding='utf-8'))
        v=cls([]); v.chars=obj['chars']; v.stoi={c:i for i,c in enumerate(v.chars)}; v.itos={i:c for c,i in v.stoi.items()}; return v

if TORCH_AVAILABLE:
    class CharRNN(nn.Module):
        def __init__(self, vocab_size, emb=96, hidden=192, layers=2, dropout=0.15):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
            self.rnn = nn.GRU(emb, hidden, layers, batch_first=True, dropout=dropout if layers>1 else 0)
            self.fc = nn.Linear(hidden, vocab_size)
        def forward(self, x, h=None):
            y,h = self.rnn(self.emb(x), h)
            return self.fc(y), h
else:
    CharRNN = object

def build_vocab(smiles_list):
    chars=set(''.join(map(str, smiles_list)))
    return Vocabulary(chars)

def make_batches(smiles_list, vocab, batch_size=64, max_len=160):
    encoded=[vocab.encode(s)[:max_len] for s in smiles_list if isinstance(s,str) and s]
    random.shuffle(encoded)
    for i in range(0, len(encoded), batch_size):
        batch=encoded[i:i+batch_size]
        if not batch: continue
        L=max(len(x) for x in batch)
        arr=np.zeros((len(batch), L), dtype=np.int64)
        for j,x in enumerate(batch): arr[j,:len(x)] = x
        yield arr

def train_rnn(corpus, out_dir, checkpoint=None, vocab_path=None, epochs=2, batch_size=64, lr=1e-3, max_len=160, device='cpu', progress=None):
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch is required for RNN training. Install pytorch or provide external samples.')
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    smiles=[str(s) for s in corpus if isinstance(s,str) and len(str(s))>0]
    if len(smiles) < 5: raise ValueError('At least five SMILES are required for RNN fine-tuning.')
    if vocab_path and Path(vocab_path).exists(): vocab=Vocabulary.load(vocab_path)
    else: vocab=build_vocab(smiles)
    model=CharRNN(len(vocab.chars))
    if checkpoint and Path(checkpoint).exists():
        try:
            state=torch.load(checkpoint, map_location='cpu')
            if isinstance(state, dict) and 'model_state_dict' in state: state=state['model_state_dict']
            model.load_state_dict(state, strict=False)
        except Exception as e:
            if progress: progress(f'Could not load checkpoint strictly; training from initialized model: {e}')
    dev=torch.device(device if device=='cuda' and torch.cuda.is_available() else 'cpu')
    model.to(dev); model.train()
    opt=torch.optim.Adam(model.parameters(), lr=float(lr))
    loss_fn=nn.CrossEntropyLoss(ignore_index=0)
    logs=[]
    for ep in range(1, int(epochs)+1):
        losses=[]
        for arr in make_batches(smiles, vocab, int(batch_size), int(max_len)):
            x=torch.tensor(arr[:,:-1], dtype=torch.long, device=dev)
            y=torch.tensor(arr[:,1:], dtype=torch.long, device=dev)
            logits,_=model(x)
            loss=loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        mean_loss=float(np.mean(losses)) if losses else np.nan
        logs.append({'epoch':ep,'loss':mean_loss})
        if progress: progress(f'RNN fine-tuning epoch {ep}/{epochs}, loss={mean_loss:.4f}')
    ckpt_path=out_dir/'checkpoint.pt'
    torch.save(model.state_dict(), ckpt_path)
    vocab.save(out_dir/'vocab.json')
    pd.DataFrame(logs).to_csv(out_dir/'training_log.csv', index=False)
    return model, vocab, str(ckpt_path), str(out_dir/'vocab.json'), pd.DataFrame(logs)

def sample_rnn(checkpoint, vocab_path, n=500, temperature=0.9, max_len=160, device='cpu'):
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch is required for RNN sampling.')
    vocab=Vocabulary.load(vocab_path)
    model=CharRNN(len(vocab.chars))
    state=torch.load(checkpoint, map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state: state=state['model_state_dict']
    model.load_state_dict(state, strict=False)
    dev=torch.device(device if device=='cuda' and torch.cuda.is_available() else 'cpu')
    model.to(dev); model.eval()
    out=[]
    with torch.no_grad():
        for _ in range(int(n)):
            idx=torch.tensor([[vocab.stoi['<bos>']]], dtype=torch.long, device=dev)
            h=None; ids=[]
            for _step in range(int(max_len)):
                logits,h=model(idx,h)
                probs=torch.softmax(logits[0,-1]/max(0.05,float(temperature)), dim=0)
                nxt=int(torch.multinomial(probs, 1).item())
                if vocab.itos.get(nxt)=='<eos>': break
                ids.append(nxt)
                idx=torch.tensor([[nxt]], dtype=torch.long, device=dev)
            out.append(vocab.decode(ids))
    rows=[]
    seen=set()
    for i,s in enumerate(out, start=1):
        can,err=canonicalize_smiles(s)
        valid=can is not None
        rows.append({'sample_id':f'R{i:06d}','SMILES':s,'canonical_smiles':can or '', 'valid':valid,
                     'unique': valid and can not in seen, 'failure_reason': err or ''})
        if valid: seen.add(can)
    return pd.DataFrame(rows)
