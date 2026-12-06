# -*- coding: utf-8 -*-
"""Integrity check for the strict original-token RNN bridge.

This script verifies that the pretrained checkpoint, reconstructed vocabulary and
sampler are mutually compatible. It does not train a replacement model and it does
not inject scaffold/replay samples.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rnn.fixed_vocab_trainer import (  # noqa: E402
    reconstruct_pretrained_tokens,
    build_fixed_tokens,
    sample_fixed_vocab_rnn,
)
from src.rnn.user_rnn_adapter import backend_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "external/RNN_generation/record/gutl-0050-12.2942.pth"))
    parser.add_argument("--guacamol-csv", default=str(ROOT / "external/RNN_generation/data/guacamol_train.csv"))
    parser.add_argument("--out-dir", default=str(ROOT / "outputs/rnn_integrity_check"))
    parser.add_argument("--sample-n", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    gu = Path(args.guacamol_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Backend status:")
    print(json.dumps(backend_status(), ensure_ascii=False, indent=2))

    meta = reconstruct_pretrained_tokens(gu, ckpt)
    print("\nVocabulary check:")
    print(f"  token_count = {len(meta['tokens'])}")
    print(f"  BOS = {repr(meta['BOS'])}, index = {meta['bos_index']}")
    print(f"  EOS = {repr(meta['EOS'])}, index = {meta['eos_index']}")
    print(f"  first_20_tokens = {meta['tokens'][:20]}")

    vocab = build_fixed_tokens(gu, [], ckpt, out_dir / "vocab")
    df = sample_fixed_vocab_rnn(
        checkpoint_path=ckpt,
        vocab_path=vocab["vocab_path"],
        n=args.sample_n,
        temperature=args.temperature,
        device=args.device,
    )
    df.to_csv(out_dir / "strict_rnn_sample_check.csv", index=False, encoding="utf-8-sig")
    valid_n = int(df["valid"].sum()) if len(df) else 0
    unique_n = int(df["unique"].sum()) if len(df) else 0
    print("\nSampling check:")
    print(f"  requested = {args.sample_n}")
    print(f"  returned = {len(df)}")
    print(f"  valid = {valid_n}")
    print(f"  unique = {unique_n}")
    print(f"  output = {out_dir / 'strict_rnn_sample_check.csv'}")
    if valid_n == 0:
        raise RuntimeError("Strict RNN bridge returned zero valid SMILES. Check checkpoint/vocabulary compatibility.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
