# -*- coding: utf-8 -*-
"""Diagnose the pretrained prior in isolation (no fine-tuning).

Answers the question "is the pretrained SMILES prior any good?" by sampling
directly from a pretrain cache at several top-k settings and reporting RDKit
validity and canonical uniqueness. The active-learning pipeline always
fine-tunes before sampling, so these numbers cannot be read from the normal
run logs.

Usage:
    python scripts/diagnose_prior.py --cache cache/transformer_n1273104_ep3.pt
    python scripts/diagnose_prior.py --cache cache/vae_n1273104_ep3.pt
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

from multigen.neural import (
    Tokens, TransformerLM, SeqVAE, sample_ar, sample_vae,
)


def _canonical(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    c = torch.load(args.cache, map_location=args.device, weights_only=False)
    kind, cfg = c["kind"], c["cfg"]
    tok = Tokens.from_chars(c["chars"])
    v = len(tok.chars)

    if kind == "transformer":
        model = TransformerLM(
            v, dim=cfg.dim, heads=cfg.heads, layers=cfg.layers,
            maxlen=cfg.maxlen, dropout=cfg.dropout).to(args.device)
    elif kind == "vae":
        model = SeqVAE(
            v, dim=cfg.dim, zdim=cfg.zdim, layers=cfg.layers,
            dropout=cfg.dropout).to(args.device)
    else:
        raise ValueError(f"Unsupported prior kind: {kind}")
    model.load_state_dict(c["state"])
    model.eval()

    print(f"cache={args.cache} kind={kind} n_pretrain={c.get('pretrain_n')} "
          f"maxlen={cfg.maxlen}")
    print("pretrain token-loss history:",
          ", ".join(f"ep{h['epoch']}={h['loss']:.3f}" for h in c.get("history", [])))
    print(f"sampling n={args.n} at T={args.temperature} (prior only, no fine-tuning)")
    print(f"{'top_k':>6} {'validity':>9} {'uniqueness(valid)':>19}")

    for tk in (0, 10, 20):
        if kind == "vae":
            smis = sample_vae(model, tok, args.n, cfg.maxlen, args.device,
                              args.temperature, tk)
        else:
            smis = sample_ar(model, tok, args.n, cfg.maxlen, args.device,
                             args.temperature, tk)
        can = [x for x in (_canonical(s) for s in smis) if x is not None]
        validity = len(can) / len(smis)
        uniqueness = len(set(can)) / len(can) if can else 0.0
        print(f"{tk:>6} {validity:>9.3f} {uniqueness:>19.3f}")


if __name__ == "__main__":
    main()
