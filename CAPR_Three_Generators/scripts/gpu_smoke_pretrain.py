# -*- coding: utf-8 -*-
"""Small-scale GPU pretraining smoke test.

Trains the real 6-layer/256 Transformer on a small GuacaMol subset on the
chosen device and logs per-epoch loss, raw gradient norms, clip factors and
final sampling validity. This distinguishes device/optimisation failures
(flat loss, zero gradients) from data-scale underfitting in ~1-2 minutes.

Usage:
    python scripts/gpu_smoke_pretrain.py --n 10000 --epochs 3 --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from rdkit import Chem, RDLogger

from multigen.common import load_smiles, canonical_nostereo, seed_all
from multigen.neural import Tokens, TransformerLM, SmilesData, sample_ar, _warmup_lr

RDLogger.DisableLog("rdApp.*")


def _validity(model, tok, maxlen, device, top_k):
    smis = sample_ar(model, tok, 1000, maxlen, device, 1.0, top_k)
    can = [c for c in (Chem.MolFromSmiles(s) for s in smis) if c is not None]
    return len(can) / len(smis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--maxlen", type=int, default=120)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    seed_all(42)
    s = load_smiles(str(ROOT / "external/RNN_generation/data/guacamol_train.csv"))[:args.n]
    init = [c for x in load_smiles(str(ROOT / "external/RNN_generation/data/emsmiles.csv"))
            if (c := canonical_nostereo(x))]
    s = [x for x in s if 1 < len(x) <= args.maxlen - 2]
    tok = Tokens(s + init)
    print(f"device={args.device} n={len(s)} vocab={len(tok.chars)} "
          f"arch={args.layers}L/{args.dim}d/{args.heads}h maxlen={args.maxlen}")

    model = TransformerLM(len(tok.chars), dim=args.dim, heads=args.heads,
                          layers=args.layers, maxlen=args.maxlen).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    dl = DataLoader(SmilesData(s, tok, args.maxlen), batch_size=args.batch, shuffle=True)

    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses, gnorms, factors = [], [], []
        for xb in dl:
            xb = xb.to(args.device)
            opt.zero_grad()
            logits = model(xb[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, len(tok.chars)),
                                   xb[:, 1:].reshape(-1), ignore_index=0)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            raw_gn = float(gn)
            gnorms.append(raw_gn)
            factors.append(min(1.0, args.clip / raw_gn) if raw_gn > 0 else 1.0)
            opt.step()
            step += 1
            _warmup_lr(opt, step, 100, 1e-3)
            losses.append(float(loss.detach()))
        import numpy as np
        print(f"ep{ep}: loss={np.mean(losses):.4f} "
              f"grad_norm median={np.median(gnorms):.1f} max={np.max(gnorms):.1f} "
              f"mean clip factor={np.mean(factors):.5f} "
              f"finite_weights={all(torch.isfinite(p).all() for p in model.parameters())}",
              flush=True)

    model.eval()
    for tk in (0, 10):
        print(f"post-smoke top_k={tk} validity={_validity(model, tok, args.maxlen, args.device, tk):.3f}")


if __name__ == "__main__":
    main()
