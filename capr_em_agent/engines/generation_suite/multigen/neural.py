"""Publication-grade molecular generators: GPT-style Transformer LM and sequence VAE.

Both are pretrained on a large corpus (e.g. GuacaMol) and fine-tuned on a
domain corpus. Configurable hyperparameters, fixed seeds, gradient clipping,
learning-rate warm-up / KL annealing, and standard sampling controls
(temperature + top-k) make runs reproducible and paper-ready. SAScore is not
involved anywhere.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

# Harmless notice emitted by PyTorch when a pre-norm (norm_first) encoder is used.
warnings.filterwarnings("ignore", message="enable_nested_tensor is True*")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

SOS = '^'
EOS = '$'
PAD = '_'


@dataclass
class TransformerConfig:
    dim: int = 256
    heads: int = 8
    layers: int = 6
    ff_mult: int = 4
    dropout: float = 0.1
    maxlen: int = 120
    lr: float = 1e-3
    warmup_steps: int = 100
    top_k: int = 0          # 0 = no top-k truncation
    label: str = "char-GPT(6L,256d,8h)"


@dataclass
class VAEConfig:
    dim: int = 256
    zdim: int = 128
    layers: int = 1
    dropout: float = 0.1
    maxlen: int = 120
    lr: float = 1e-3
    kl_beta_max: float = 1.0
    kl_anneal_epochs: int = 10
    top_k: int = 0
    label: str = "char-seqVAE(GRU256,z128,KL-anneal)"


class Tokens:
    """Character-level tokenizer with fixed BOS/EOS/PAD."""
    def __init__(self, smiles):
        chars = sorted(set(''.join(smiles)) - set((SOS, EOS, PAD)))
        self.chars = [PAD, SOS, EOS] + chars
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_chars(cls, chars):
        tok = cls.__new__(cls)
        tok.chars = list(chars)
        tok.stoi = {c: i for i, c in enumerate(tok.chars)}
        return tok

    def encode(self, s, n):
        ids = [self.stoi[SOS]] + [self.stoi[c] for c in s if c in self.stoi] + [self.stoi[EOS]]
        return ids[:n - 1] + [self.stoi[EOS]] if len(ids) > n else ids + [0] * (n - len(ids))

    def decode(self, seq):
        r = []
        for i in seq:
            c = self.chars[int(i)]
            if c == EOS:
                break
            if c not in (SOS, PAD):
                r.append(c)
        return ''.join(r)


class SmilesData(Dataset):
    def __init__(self, smiles, tok, n):
        self.x = torch.tensor([tok.encode(s, n) for s in smiles], dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


# --------------------------------------------------------------------------- #
# Transformer LM (GPT-style decoder-only)
# --------------------------------------------------------------------------- #
class TransformerLM(nn.Module):
    def __init__(self, v, dim=256, heads=8, layers=6, maxlen=120, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(v, dim, padding_idx=0)
        self.pos = nn.Embedding(maxlen, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            batch_first=True, dropout=dropout, activation='gelu', norm_first=True,
        )
        self.net = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(dim, v)

    def forward(self, x):
        b, t = x.shape
        h = self.emb(x) + self.pos(torch.arange(t, device=x.device))[None, :, :]
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        return self.out(self.net(h, mask=mask))


# --------------------------------------------------------------------------- #
# Sequence VAE with KL annealing
# --------------------------------------------------------------------------- #
class SeqVAE(nn.Module):
    def __init__(self, v, dim=256, zdim=128, layers=1, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.zdim = zdim
        self.emb = nn.Embedding(v, dim, padding_idx=0)
        self.encoder = nn.GRU(dim, dim, layers, batch_first=True, bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.mu = nn.Linear(dim * 2, zdim)
        self.logvar = nn.Linear(dim * 2, zdim)
        self.z2h = nn.Linear(zdim, dim)
        self.decoder = nn.GRU(dim + zdim, dim, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.out = nn.Linear(dim, v)

    def encode(self, x):
        # PAD tokens must not update the bidirectional encoder states.
        lengths = (x != 0).sum(dim=1).clamp(min=1).to(device="cpu")
        embedded = self.emb(x)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True,
                                      enforce_sorted=False)
        _, h = self.encoder(packed)
        h = torch.cat((h[-2], h[-1]), dim=-1)
        return self.mu(h), self.logvar(h)

    def decode_logits(self, x, z):
        emb = self.emb(x)
        inp = torch.cat((emb, z[:, None, :].expand(-1, x.size(1), -1)), -1)
        h = self.z2h(z).unsqueeze(0).repeat(self.decoder.num_layers, 1, 1)
        return self.out(self.decoder(inp, h)[0])

    def forward(self, x, beta=1.0):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(.5 * lv)
        logits = self.decode_logits(x[:, :-1], z)
        return logits, mu, lv, beta


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _sample_ar_logits(model, tok, n, maxlen, device, temperature, top_k,
                      keep_sos=False, batch_size=256):
    """Batched autoregressive sampling; returns (smiles, avg_token_logprob).

    Batching cuts CUDA kernel launches ~batch_size-fold versus per-sequence
    sampling (millions of tiny launches can destabilize WDDM over long runs).
    """
    model.eval()
    pad, sos, eos = tok.stoi[PAD], tok.stoi[SOS], tok.stoi[EOS]
    smis_all, lp_all = [], []
    n = int(n)
    for start in range(0, n, batch_size):
        bs = min(batch_size, n - start)
        ids = torch.full((bs, 1), sos, dtype=torch.long, device=device)
        finished = torch.zeros(bs, dtype=torch.bool, device=device)
        logp_sum = torch.zeros(bs, device=device)
        n_tok = torch.zeros(bs, device=device)
        for _ in range(maxlen - 1):
            logits = model(ids)[:, -1, :] / max(float(temperature), 1e-3)
            logits[:, pad] = -1e9
            logits[:, sos] = -1e9
            if top_k and top_k > 0:
                k = min(int(top_k), logits.size(-1))
                v, _ = torch.topk(logits, k, dim=-1)
                logits = logits.masked_fill(logits < v[:, [-1]], -1e9)
            probs_t = logits.softmax(-1)
            nxt = torch.multinomial(probs_t, 1)
            lp = torch.log(probs_t.gather(1, nxt).squeeze(1) + 1e-12)
            nxt = nxt.squeeze(1)
            active = ~finished
            logp_sum += torch.where(active, lp, torch.zeros_like(lp))
            n_tok += active.to(n_tok.dtype)
            finished = finished | (nxt == eos)
            nxt = torch.where(active, nxt, torch.full_like(nxt, pad))
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            if bool(finished.all()):
                break
        for i in range(bs):
            smis_all.append(tok.decode(ids[i, 1:].tolist()))
            lp_all.append(float(logp_sum[i].item()) / max(1.0, float(n_tok[i].item())))
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    return smis_all, lp_all


@torch.no_grad()
def sample_ar(model, tok, n, maxlen, device, temperature, top_k=0):
    smis, _ = _sample_ar_logits(model, tok, n, maxlen, device, temperature, top_k)
    return smis


@torch.no_grad()
def sample_vae(model, tok, n, maxlen, device, temperature, top_k=0, batch_size=256):
    model.eval()
    pad, sos, eos = tok.stoi[PAD], tok.stoi[SOS], tok.stoi[EOS]
    out = []
    n = int(n)
    for start in range(0, n, batch_size):
        bs = min(batch_size, n - start)
        z = torch.randn(bs, model.zdim, device=device)
        h = model.z2h(z).unsqueeze(0).repeat(model.decoder.num_layers, 1, 1)
        cur = torch.full((bs,), sos, dtype=torch.long, device=device)
        finished = torch.zeros(bs, dtype=torch.bool, device=device)
        seq = []
        for _ in range(maxlen - 1):
            logits, h = model.decoder(
                torch.cat((model.emb(cur[:, None]), z[:, None, :]), -1), h)
            y = model.out(logits[:, -1, :]) / max(float(temperature), 1e-3)
            y[:, pad] = -1e9
            y[:, sos] = -1e9
            if top_k and top_k > 0:
                k = min(int(top_k), y.size(-1))
                v, _ = torch.topk(y, k, dim=-1)
                y = y.masked_fill(y < v[:, [-1]], -1e9)
            nxt = torch.multinomial(y.softmax(-1), 1).squeeze(1)
            nxt = torch.where(finished, torch.full_like(nxt, pad), nxt)
            finished = finished | (nxt == eos)
            seq.append(nxt)
            cur = nxt
            if bool(finished.all()):
                break
        ids = torch.stack(seq, dim=1)
        for i in range(bs):
            out.append(tok.decode(ids[i].tolist()))
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _warmup_lr(optimizer, step, warmup, base_lr):
    if warmup > 0 and step < warmup:
        for g in optimizer.param_groups:
            g['lr'] = base_lr * (step + 1) / warmup


def _mle_train(model, tok, dl, opt, device, epochs, clip=1.0, warmup=0, beta=1.0, is_vae=False,
               log_every=0, tag="train"):
    history = []
    step = 0
    base_lr = opt.param_groups[0]['lr']  # capture once; feeding the live lr back here would decay geometrically
    for ep in range(1, int(epochs) + 1):
        model.train()
        losses = []
        for x in dl:
            x = x.to(device)
            opt.zero_grad()
            if is_vae:
                logits, mu, lv, _ = model(x, beta=beta)
                recon = F.cross_entropy(logits.reshape(-1, len(tok.chars)), x[:, 1:].reshape(-1), ignore_index=0)
                kl = -0.5 * (1 + lv - mu.square() - lv.exp()).sum(-1).mean()
                loss = recon + beta * kl
            else:
                logits = model(x[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, len(tok.chars)), x[:, 1:].reshape(-1), ignore_index=0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            step += 1
            _warmup_lr(opt, step, warmup, base_lr)
            losses.append(loss.item())
            if log_every and (step <= 20 or step % log_every == 0):
                print(f"[{tag}] ep{ep} step{step} loss={loss.item():.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e}", flush=True)
        avg = sum(losses) / len(losses)
        history.append({'epoch': ep, 'loss': avg})
        if log_every:
            print(f"[{tag}] epoch {ep}/{epochs} avg_loss={avg:.4f}", flush=True)
    return history


def _train_transformer(corpus, tok, cfg: TransformerConfig, n, epochs, batch, device, temperature, seed,
                       pretrain=None, pretrain_epochs=0):
    model = TransformerLM(len(tok.chars), dim=cfg.dim, heads=cfg.heads, layers=cfg.layers,
                          maxlen=cfg.maxlen, dropout=cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    history = []
    if pretrain and int(pretrain_epochs) > 0:
        dl0 = DataLoader(SmilesData(pretrain, tok, cfg.maxlen), batch_size=batch, shuffle=True)
        history += _mle_train(model, tok, dl0, opt, device, pretrain_epochs, warmup=cfg.warmup_steps)
    dl = DataLoader(SmilesData(corpus, tok, cfg.maxlen), batch_size=batch, shuffle=True)
    history += _mle_train(model, tok, dl, opt, device, epochs, warmup=cfg.warmup_steps)
    samples = sample_ar(model, tok, n, cfg.maxlen, device, temperature, cfg.top_k)
    return samples, history, model


def _train_vae(corpus, tok, cfg: VAEConfig, n, epochs, batch, device, temperature, seed,
               pretrain=None, pretrain_epochs=0):
    model = SeqVAE(len(tok.chars), dim=cfg.dim, zdim=cfg.zdim, layers=cfg.layers, dropout=cfg.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history = []
    if pretrain and int(pretrain_epochs) > 0:
        dl0 = DataLoader(SmilesData(pretrain, tok, cfg.maxlen), batch_size=batch, shuffle=True)
        for hh in _mle_train(model, tok, dl0, opt, device, pretrain_epochs, is_vae=True):
            history.append(hh)
    for ep in range(1, int(epochs) + 1):
        beta = cfg.kl_beta_max * min(1.0, ep / max(1, cfg.kl_anneal_epochs))
        dl = DataLoader(SmilesData(corpus, tok, cfg.maxlen), batch_size=batch, shuffle=True)
        h = _mle_train(model, tok, dl, opt, device, 1, beta=beta, is_vae=True)
        h[0]['epoch'] = ep
        h[0]['beta'] = beta
        history.append(h[0])
    samples = sample_vae(model, tok, n, cfg.maxlen, device, temperature, cfg.top_k)
    return samples, history, model


def train_generate(kind, smiles, n, epochs, batch, maxlen, seed, device='cpu', temperature=1.0,
                   layers=None, dim=None, heads=None, top_k=0,
                   kl_beta_max=1.0, kl_anneal_epochs=10,
                   pretrain_smiles=None, pretrain_epochs=0,
                   lr=1e-3, warmup_steps=100):
    """Train a generator on `smiles` and sample `n` molecules.

    kind: 'transformer' | 'vae'
    pretrain_smiles: optional larger corpus used for a first MLE phase
      (`pretrain_epochs`).
    """
    from .common import seed_all
    seed_all(seed)
    smiles = [s for s in smiles if 1 < len(s) <= maxlen - 2]
    if not smiles:
        raise ValueError('No usable training SMILES')
    pretrain = None
    if pretrain_smiles is not None and len(pretrain_smiles) > 10:
        pretrain = [s for s in pretrain_smiles if 1 < len(s) <= maxlen - 2]
        if len(pretrain) > 200000:
            import random as _random
            _random.seed(seed)
            pretrain = _random.sample(pretrain, 200000)
    # Tokenizer must cover both the pretraining and domain characters.
    tok = Tokens(smiles + (pretrain or []))
    kind = str(kind).lower()
    if kind == 'transformer':
        cfg = TransformerConfig(maxlen=maxlen, lr=lr, top_k=top_k)
        if layers is not None: cfg.layers = int(layers)
        if dim is not None: cfg.dim = int(dim)
        if heads is not None: cfg.heads = int(heads)
        cfg.warmup_steps = int(warmup_steps)
        samples, history, model = _train_transformer(
            smiles, tok, cfg, n, epochs, batch, device, temperature, seed,
            pretrain=pretrain, pretrain_epochs=pretrain_epochs)
        return samples, history, model, tok
    if kind == 'vae':
        cfg = VAEConfig(maxlen=maxlen, lr=lr, kl_beta_max=kl_beta_max, kl_anneal_epochs=kl_anneal_epochs)
        if layers is not None: cfg.layers = int(layers)
        if dim is not None: cfg.dim = int(dim)
        cfg.top_k = int(top_k)
        samples, history, model = _train_vae(
            smiles, tok, cfg, n, epochs, batch, device, temperature, seed,
            pretrain=pretrain, pretrain_epochs=pretrain_epochs)
        return samples, history, model, tok
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Pretrain-once cache: build the base weights once, fine-tune per round
# --------------------------------------------------------------------------- #
PRETRAIN_CAP = 2_000_000   # effectively no cap; full GuacaMol encoded ≈ 1.2GB RAM


def _filter_len(ss, maxlen):
    return [s for s in ss if 1 < len(s) <= maxlen - 2]


def build_pretrain_cache(kind, pretrain_smiles, domain_smiles, maxlen, batch, device, seed,
                         pretrain_epochs, layers=None, dim=None, heads=None,
                         lr=1e-3, warmup_steps=100):
    """Pretrain once on `pretrain_smiles`; returns a reusable weight cache.

    The tokenizer covers pretrain + domain characters so every later fine-tune
    round (whose molecules come from the same vocabulary) is supported.
    """
    from .common import seed_all
    seed_all(seed)
    kind = str(kind).lower()
    domain = _filter_len(domain_smiles, maxlen)
    pretrain = _filter_len(pretrain_smiles, maxlen)
    if not pretrain:
        raise ValueError('Pretraining corpus is empty after length filtering')
    if len(pretrain) > PRETRAIN_CAP:
        import random as _random
        _random.seed(seed)
        pretrain = _random.sample(pretrain, PRETRAIN_CAP)
    tok = Tokens(pretrain + domain)

    if kind == 'transformer':
        cfg = TransformerConfig(maxlen=maxlen, lr=lr, warmup_steps=warmup_steps)
        if layers is not None: cfg.layers = int(layers)
        if dim is not None: cfg.dim = int(dim)
        if heads is not None: cfg.heads = int(heads)
        model = TransformerLM(len(tok.chars), dim=cfg.dim, heads=cfg.heads, layers=cfg.layers,
                              maxlen=cfg.maxlen, dropout=cfg.dropout).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
        dl = DataLoader(SmilesData(pretrain, tok, cfg.maxlen), batch_size=batch, shuffle=True)
        hist = _mle_train(model, tok, dl, opt, device, pretrain_epochs, warmup=cfg.warmup_steps,
                          log_every=250, tag='pretrain')
        return {'kind': kind, 'cfg': cfg, 'chars': tok.chars, 'state': model.state_dict(),
                'pretrain_n': len(pretrain), 'history': hist}

    if kind == 'vae':
        cfg = VAEConfig(maxlen=maxlen, lr=lr)
        if layers is not None: cfg.layers = int(layers)
        if dim is not None: cfg.dim = int(dim)
        model = SeqVAE(len(tok.chars), dim=cfg.dim, zdim=cfg.zdim, layers=cfg.layers,
                       dropout=cfg.dropout).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        hist = []
        dl = DataLoader(SmilesData(pretrain, tok, cfg.maxlen), batch_size=batch, shuffle=True)
        for ep in range(1, int(pretrain_epochs) + 1):
            beta = cfg.kl_beta_max * min(1.0, ep / max(1, cfg.kl_anneal_epochs))
            h = _mle_train(model, tok, dl, opt, device, 1, beta=beta, is_vae=True,
                           log_every=250, tag='pretrain')
            h[0]['epoch'] = ep; h[0]['beta'] = beta; hist.append(h[0])
        return {'kind': kind, 'cfg': cfg, 'chars': tok.chars, 'state': model.state_dict(),
                'pretrain_n': len(pretrain), 'history': hist}

    raise ValueError(kind)


def fine_tune_from_cache(cache, corpus, n, epochs, batch, device='cpu', temperature=1.0, seed=42,
                         ft_lr=None, top_k=None):
    """Start from the cached pretrained weights, fine-tune on `corpus`, sample `n`.

    Sampling top-k is a decode-time setting and overrides whatever was stored
    in the pretrain cache (the cache is built without a sampling policy).
    """
    from .common import seed_all
    seed_all(seed)
    kind = cache['kind']
    cfg = cache['cfg']
    if top_k is not None:
        cfg.top_k = int(top_k)
    tok = Tokens.from_chars(cache['chars'])
    corpus = _filter_len(corpus, cfg.maxlen)
    if not corpus:
        raise ValueError('No usable fine-tuning SMILES')

    if kind == 'transformer':
        model = TransformerLM(len(tok.chars), dim=cfg.dim, heads=cfg.heads, layers=cfg.layers,
                              maxlen=cfg.maxlen, dropout=cfg.dropout).to(device)
        model.load_state_dict(cache['state'])
        opt = torch.optim.AdamW(model.parameters(), lr=float(ft_lr or cfg.lr), weight_decay=0.01)
        dl = DataLoader(SmilesData(corpus, tok, cfg.maxlen), batch_size=batch, shuffle=True)
        hist = _mle_train(model, tok, dl, opt, device, epochs, log_every=250, tag='finetune')
        samples = sample_ar(model, tok, n, cfg.maxlen, device, temperature, cfg.top_k)
        return samples, hist, model, tok

    if kind == 'vae':
        model = SeqVAE(len(tok.chars), dim=cfg.dim, zdim=cfg.zdim, layers=cfg.layers,
                       dropout=cfg.dropout).to(device)
        model.load_state_dict(cache['state'])
        opt = torch.optim.Adam(model.parameters(), lr=float(ft_lr or cfg.lr))
        hist = []
        for ep in range(1, int(epochs) + 1):
            beta = cfg.kl_beta_max * min(1.0, ep / max(1, cfg.kl_anneal_epochs))
            dl = DataLoader(SmilesData(corpus, tok, cfg.maxlen), batch_size=batch, shuffle=True)
            h = _mle_train(model, tok, dl, opt, device, 1, beta=beta, is_vae=True,
                           log_every=250, tag='finetune')
            h[0]['epoch'] = ep; h[0]['beta'] = beta; hist.append(h[0])
        samples = sample_vae(model, tok, n, cfg.maxlen, device, temperature, cfg.top_k)
        return samples, hist, model, tok

    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Disk persistence for the pretrain cache
# --------------------------------------------------------------------------- #
def save_pretrain_cache(cache: dict, path) -> None:
    """Persist a pretrain cache (weights/config/vocab) to disk."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)


def load_pretrain_cache(path, device=None) -> dict:
    """Load a pretrain cache; tensors are moved to `device` when given."""
    return torch.load(path, map_location=device, weights_only=False)
