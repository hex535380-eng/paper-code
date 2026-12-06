#!/usr/bin/env python3
"""Verify the current canonicalized fine-tuning CSV without confusing it with the raw upload.

The original 1456-row upload is retained in data/finetune for provenance.
The active CSV is the 1329-row RDKit canonicalized, stereochemistry-removed corpus.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AUDIT = json.loads((ROOT / 'data/finetune/DATASET_AUDIT.json').read_text(encoding='utf-8'))
ACTIVE = ROOT / 'external/RNN_generation/data/emsmiles.csv'
ARCHIVE = ROOT / 'data/finetune/emsmiles_uploaded_20261124.csv'
DERIVED = ROOT / 'data/finetune/emsmiles_canonical_nostereo_unique_1329.csv'
LEGACY = ROOT / 'data/uploaded/d6a6ed6d_emsmiles_csv'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    if LEGACY.exists():
        raise RuntimeError(f'Legacy fine-tuning copy still exists: {LEGACY}')
    for path in (ACTIVE, ARCHIVE, DERIVED):
        if not path.is_file():
            raise RuntimeError(f'Missing expected CSV: {path}')

    original_hash = AUDIT['sha256_original']
    if sha256(ARCHIVE) != original_hash:
        raise RuntimeError('Original uploaded source CSV changed: ' + str(ARCHIVE))

    # Compare active data with the provided, canonicalized 1329-molecule corpus.
    actual_hash = sha256(ACTIVE)
    dedup_hash = sha256(DERIVED)
    if actual_hash != dedup_hash:
        raise RuntimeError(
            'Active fine-tuning CSV does not match the verified deduplicated dataset.\n'
            f'Active SHA256: {actual_hash}\nVerified SHA256: {dedup_hash}'
        )

    from multigen.common import load_smiles, canonical_nostereo
    raw = load_smiles(str(ACTIVE))
    unique = list(dict.fromkeys(c for s in raw if (c := canonical_nostereo(s))))
    if len(raw) != 1329 or len(unique) != 1329:
        raise RuntimeError(f'Unexpected active corpus counts: raw={len(raw)} unique={len(unique)}')
    if raw != unique:
        raise RuntimeError('Active CSV is not in canonical, deduplicated order')

    print(f'DATASET OK: raw={len(raw)}, R1 unique={len(unique)}, max replacements={len(unique)//2}')
    print(f'ACTIVE: {ACTIVE}\nSHA256: {actual_hash}')
    print(f'ORIGINAL UPLOAD (archived): {ARCHIVE}\nSHA256: {original_hash}')


if __name__ == '__main__':
    verify()
