from __future__ import annotations

import contextlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from src.molecule_utils import canonicalize_smiles
from src.utils.io import ensure_dir

def _configure_torch_threads() -> None:
    if torch is not None:
        try:
            current = int(torch.get_num_threads())
            if current > 4:
                torch.set_num_threads(4)
        except Exception:
            pass


BASE = Path(__file__).resolve().parents[2]
BACKEND_ROOT = BASE / "external" / "RNN_generation"
DEFAULT_PRETRAIN_CORPUS = BACKEND_ROOT / "data" / "guacamol_train.csv"


@contextlib.contextmanager
def _backend_on_path():
    """Temporarily expose the original RNN_generation package for tokenizer reuse."""
    parent = str(BACKEND_ROOT.parent)
    added = False
    if parent not in sys.path:
        sys.path.insert(0, parent)
        added = True
    try:
        yield
    finally:
        if added:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass


def _original_modules():
    with _backend_on_path():
        from RNN_generation import configs as cfg  # type: ignore
        from RNN_generation.utils import smi_tools  # type: ignore
    return cfg, smi_tools


def _read_smiles_column(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        return []
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return []
    if df.empty:
        return []
    for col in ["SMILES", "smiles", "Smiles", "canonical_smiles", "mol", "Molecule"]:
        if col in df.columns:
            return [str(x).strip() for x in df[col].dropna().astype(str).tolist() if str(x).strip() and str(x).strip().lower() != "nan"]
    return [str(x).strip() for x in df.iloc[:, 0].dropna().astype(str).tolist() if str(x).strip() and str(x).strip().lower() != "nan"]


def _read_smiles_any(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    if p.suffix.lower() == ".csv":
        return _read_smiles_column(p)
    rows = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.lower() == "smiles":
            continue
        rows.append(line.split()[0])
    return rows


def _canonical_unique(smiles: list[str]) -> list[str]:
    out, seen = [], set()
    for s in smiles:
        can, _ = canonicalize_smiles(s)
        if can and can not in seen:
            out.append(can)
            seen.add(can)
    return out


def _checkpoint_state(checkpoint_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if torch is None:
        raise RuntimeError("PyTorch is required for fixed-vocabulary RNN training/sampling.")
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt, ckpt["model"]
    if isinstance(ckpt, dict):
        return {"model": ckpt}, ckpt
    raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")


def infer_checkpoint_architecture(checkpoint_path: str | Path) -> dict[str, int]:
    _, state = _checkpoint_state(checkpoint_path)
    if "lstm.weight_ih_l0" not in state or "linear.weight" not in state:
        raise ValueError(
            "Checkpoint does not look like the uploaded NNLM/LSTM checkpoint. "
            "Required keys: lstm.weight_ih_l0 and linear.weight."
        )
    input_size = int(state["lstm.weight_ih_l0"].shape[1])
    hidden_size = int(state["lstm.weight_ih_l0"].shape[0] // 4)
    output_size = int(state["linear.weight"].shape[0])
    num_layers = 0
    while f"lstm.weight_ih_l{num_layers}" in state:
        num_layers += 1
    return {"vocab_size": input_size, "output_size": output_size, "hidden_size": hidden_size, "num_layers": max(1, num_layers)}


def _load_saved_tokens_if_available(search_dirs: list[Path], checkpoint_vocab_size: int) -> list[str] | None:
    for d in search_dirs:
        for name in ["guacamol_tokens.json", "guacamol_vocab.json", "tokens.json", "vocab.json", "fixed_guacamol_vocab.json"]:
            f = Path(d) / name
            if f.exists():
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                    tokens = obj.get("tokens") if isinstance(obj, dict) else obj
                    if isinstance(tokens, list) and len(tokens) == checkpoint_vocab_size:
                        return [str(x) for x in tokens]
                except Exception:
                    continue
    return None


def reconstruct_pretrained_tokens(guacamol_csv: str | Path, checkpoint_path: str | Path) -> dict[str, Any]:
    """Reconstruct the exact token order used by the uploaded RNN_generation code.

    The original implementation used smi_tools.gather_tokens([BOS+smi+EOS]), which
    returns a sorted token set. The checkpoint input/output dimensions are tied to
    this exact token order; changing it silently corrupts the model semantics.
    """
    arch = infer_checkpoint_architecture(checkpoint_path)
    vocab_size = int(arch["vocab_size"])
    search_dirs = [Path(checkpoint_path).parent, BASE / "models" / "vocab"]
    saved = _load_saved_tokens_if_available(search_dirs, vocab_size)
    cfg, smi_tools = _original_modules()
    if saved is not None:
        tokens = saved
        source = "saved_token_file"
    else:
        raw_smiles = _read_smiles_column(Path(guacamol_csv))
        if not raw_smiles:
            raise ValueError(f"No SMILES were found in pretrained vocabulary corpus: {guacamol_csv}")
        smiles_with_marks = [cfg.BOS + s + cfg.EOS for s in raw_smiles]
        tokens = smi_tools.gather_tokens(smiles_with_marks, single_split=cfg.SINGLE_TOKENIZE)
        source = "reconstructed_by_original_smi_tools.gather_tokens"
    if len(tokens) != vocab_size:
        raise ValueError(
            f"Reconstructed token count ({len(tokens)}) does not match checkpoint vocabulary size ({vocab_size}). "
            "Do not fine-tune/sample because the checkpoint-token mapping would be unsafe."
        )
    if getattr(cfg, "BOS", "^") not in tokens or getattr(cfg, "EOS", " ") not in tokens:
        raise ValueError("Reconstructed token list does not contain the original BOS/EOS tokens.")
    return {
        "tokens": tokens,
        "arch": arch,
        "source": source,
        "BOS": cfg.BOS,
        "EOS": cfg.EOS,
        "SINGLE_TOKENIZE": bool(cfg.SINGLE_TOKENIZE),
        "bos_index": int(tokens.index(cfg.BOS)),
        "eos_index": int(tokens.index(cfg.EOS)),
    }


def build_fixed_tokens(guacamol_csv: str | Path, target_smiles: list[str], checkpoint_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Save a checkpoint-compatible vocabulary without adding new tokens.

    GuacaMol/pretraining SMILES are used only to recover the original token order.
    Target/template/feedback molecules are never mixed into this vocabulary. If a
    target molecule contains OOV tokens, it is excluded from fine-tuning and logged.
    """
    out_dir = ensure_dir(out_dir)
    meta = reconstruct_pretrained_tokens(guacamol_csv, checkpoint_path)
    payload = {
        "tokens": meta["tokens"],
        "token_to_idx": {t: i for i, t in enumerate(meta["tokens"])},
        "arch": meta["arch"],
        "source": meta["source"],
        "guacamol_csv": str(guacamol_csv),
        "checkpoint_path": str(checkpoint_path),
        "BOS": meta["BOS"],
        "EOS": meta["EOS"],
        "SINGLE_TOKENIZE": meta["SINGLE_TOKENIZE"],
        "bos_index": meta["bos_index"],
        "eos_index": meta["eos_index"],
        "scientific_note": (
            "The token order is reconstructed from the original RNN_generation tokenizer and pretrained corpus. "
            "No target-domain tokens are appended; OOV target SMILES are excluded rather than mapped to <UNK>."
        ),
    }
    vocab_path = out_dir / "fixed_guacamol_vocab.json"
    vocab_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"vocab_path": str(vocab_path), "tokens": meta["tokens"], "arch": meta["arch"], "meta": payload}


class FixedVocabNNLM(nn.Module):
    """NNLM-compatible module with the same state_dict keys as RNN_generation.models.clm_rnn.NNLM."""

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.lstm = nn.LSTM(
            input_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=float(dropout) if self.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.linear = nn.Linear(self.hidden_size, self.vocab_size)

    def init_states(self, batch_size: int, device: torch.device):
        h = torch.zeros(self.num_layers, int(batch_size), self.hidden_size, device=device)
        c = torch.zeros(self.num_layers, int(batch_size), self.hidden_size, device=device)
        return h, c

    def forward(self, x, hidden=None):
        y, hidden = self.lstm(x, hidden)
        logits = self.linear(y)
        return logits, hidden


def _load_vocab_payload(vocab_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(vocab_path).read_text(encoding="utf-8"))


def _load_tokens(vocab_path: str | Path) -> list[str]:
    return list(_load_vocab_payload(vocab_path)["tokens"])


def _tokenize_with_original(s: str, tokens: list[str], add_marks: bool = True) -> list[str]:
    cfg, smi_tools = _original_modules()
    text = (cfg.BOS + str(s) + cfg.EOS) if add_marks else str(s)
    return smi_tools.tokenize_smiles(text, tokens)


def _split_trainable_smiles(smiles: list[str], tokens: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    trainable, excluded = [], []
    for s in smiles:
        try:
            _tokenize_with_original(s, tokens, add_marks=True)
            trainable.append(s)
        except Exception as exc:
            excluded.append({"SMILES": s, "reason": str(exc)})
    return trainable, excluded


def _encode_smiles_safe(s: str, tokens: list[str], eos_token: str, max_len: int = 200) -> list[int]:
    token_to_idx = {t: i for i, t in enumerate(tokens)}
    tks = _tokenize_with_original(s, tokens, add_marks=True)
    if len(tks) > max_len:
        # Preserve BOS and force EOS at the end when truncation is unavoidable.
        tks = tks[: max_len]
        if tks[-1] != eos_token:
            tks[-1] = eos_token
    return [token_to_idx[t] for t in tks]


def _make_batches(smiles: list[str], tokens: list[str], batch_size: int, max_len: int = 200):
    vocab_size = len(tokens)
    cfg, _ = _original_modules()
    encoded = [_encode_smiles_safe(s, tokens, eos_token=cfg.EOS, max_len=max_len) for s in smiles if s]
    random.shuffle(encoded)
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start:start + batch_size]
        if not chunk:
            continue
        L = max(len(x) for x in chunk)
        if L < 2:
            continue
        x_idx = torch.zeros((len(chunk), L - 1), dtype=torch.long)
        y_idx = torch.zeros((len(chunk), L - 1), dtype=torch.long)
        mask = torch.zeros((len(chunk), L - 1), dtype=torch.bool)
        for i, ids in enumerate(chunk):
            xi, yi = ids[:-1], ids[1:]
            x_idx[i, :len(xi)] = torch.tensor(xi, dtype=torch.long)
            y_idx[i, :len(yi)] = torch.tensor(yi, dtype=torch.long)
            mask[i, :len(yi)] = True
        x = torch.nn.functional.one_hot(x_idx, num_classes=vocab_size).float()
        yield x, y_idx, mask


def train_fixed_vocab_rnn(
    corpus_file: str | Path,
    out_dir: str | Path,
    checkpoint_in: str | Path,
    guacamol_csv: str | Path,
    epochs: int = 2,
    batch_size: int = 128,
    lr: float = 1e-4,
    device: str = "cpu",
    max_len: int = 200,
    progress: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Fine-tune the uploaded checkpoint using the original token order.

    Only valid, checkpoint-token-compatible target SMILES are used for optimization.
    GuacaMol is never appended to the fine-tuning corpus.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for fixed-vocabulary RNN training.")
    _configure_torch_threads()
    out_dir = ensure_dir(out_dir)
    original_smiles = _canonical_unique(_read_smiles_any(corpus_file))
    if len(original_smiles) < 1:
        raise ValueError("No valid SMILES were found in the fine-tuning corpus.")
    vocab_meta = build_fixed_tokens(guacamol_csv, original_smiles, checkpoint_in, out_dir)
    tokens = vocab_meta["tokens"]
    arch = vocab_meta["arch"]
    vocab_size = int(arch["vocab_size"])
    if int(arch["output_size"]) != vocab_size:
        raise ValueError(f"Checkpoint input/output vocabulary mismatch: {arch}")
    smiles, excluded = _split_trainable_smiles(original_smiles, tokens)
    pd.DataFrame(excluded).to_csv(out_dir / "excluded_oov_smiles.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"SMILES": smiles}).to_csv(out_dir / "trainable_smiles_after_oov_filter.csv", index=False, encoding="utf-8-sig")
    if len(smiles) < 1:
        raise ValueError(
            "All fine-tuning SMILES contain tokens outside the pretrained RNN vocabulary. "
            "Check reaction-template outputs or the pretrained corpus/vocabulary."
        )
    model = FixedVocabNNLM(vocab_size=vocab_size, hidden_size=int(arch["hidden_size"]), num_layers=int(arch["num_layers"]))
    ckpt, state = _checkpoint_state(checkpoint_in)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint state_dict is not NNLM-compatible. missing={missing}; unexpected={unexpected}")
    log_rows = []
    import os
    if os.environ.get("CAPR_CUDNN_OFF") == "1":
        torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if str(device).lower() == "cuda" and torch.cuda.is_available() else "cpu")
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    criterion = nn.CrossEntropyLoss(reduction="none")
    epochs = max(1, int(epochs))
    batch_size = max(1, int(batch_size))
    for ep in range(1, epochs + 1):
        losses = []
        model.train()
        for x, y, mask in _make_batches(smiles, tokens, batch_size=batch_size, max_len=max_len):
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            opt.zero_grad()
            logits, _ = model(x, None)
            loss_all = criterion(logits.reshape(-1, vocab_size), y.reshape(-1)).reshape(y.shape)
            loss = (loss_all * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else math.nan
        log_rows.append({
            "epoch": ep,
            "loss": mean_loss,
            "n_input_smiles": len(original_smiles),
            "n_trainable_smiles": len(smiles),
            "n_excluded_oov": len(excluded),
            "mode": "original_tokenizer_target_only_finetune",
        })
        if progress:
            progress(f"Original-token RNN fine-tuning epoch {ep}/{epochs}; loss={mean_loss:.4f}; trainable={len(smiles)}")
    checkpoint_out = out_dir / "checkpoint_original_tokenizer_round.pth"
    bad = [name for name, p in model.state_dict().items() if not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(
            f"Non-finite weights after fine-tuning ({bad[:3]}); checkpoint NOT saved, "
            "the previous checkpoint remains usable. Lower --lr or inspect the corpus.")
    payload = dict(ckpt) if isinstance(ckpt, dict) else {"model": {}}
    payload["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload["fixed_vocab_path"] = str(vocab_meta["vocab_path"])
    payload["fixed_vocab_note"] = "Original RNN_generation token order; target-only fine-tuning corpus; OOV targets excluded."
    payload["epochs"] = int(payload.get("epochs", 0)) + epochs
    torch.save(payload, checkpoint_out)
    pd.DataFrame(log_rows).to_csv(out_dir / "fixed_vocab_finetune_log.csv", index=False)
    summary = {
        "checkpoint_in": str(checkpoint_in),
        "checkpoint_out": str(checkpoint_out),
        "vocab_path": vocab_meta["vocab_path"],
        "n_input_smiles": len(original_smiles),
        "n_trainable_smiles": len(smiles),
        "n_excluded_oov": len(excluded),
        "vocab_size": vocab_size,
        "hidden_size": int(arch["hidden_size"]),
        "num_layers": int(arch["num_layers"]),
        "bos_index": vocab_meta["meta"]["bos_index"],
        "eos_index": vocab_meta["meta"]["eos_index"],
        "tokenizer_source": vocab_meta["meta"]["source"],
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    (out_dir / "fixed_vocab_training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"checkpoint": str(checkpoint_out), "vocab": vocab_meta["vocab_path"], "log": str(out_dir / "fixed_vocab_finetune_log.csv")}


def sample_fixed_vocab_rnn(
    checkpoint_path: str | Path,
    vocab_path: str | Path,
    n: int = 500,
    temperature: float = 0.9,
    max_len: int = 200,
    min_len: int = 1,
    device: str = "cpu",
) -> pd.DataFrame:
    if torch is None:
        raise RuntimeError("PyTorch is required for fixed-vocabulary RNN sampling.")
    _configure_torch_threads()
    payload = _load_vocab_payload(vocab_path)
    tokens = list(payload["tokens"])
    cfg, _ = _original_modules()
    bos_token = payload.get("BOS", cfg.BOS)
    eos_token = payload.get("EOS", cfg.EOS)
    if bos_token not in tokens or eos_token not in tokens:
        raise ValueError("Vocabulary file lacks original BOS/EOS tokens; sampling is unsafe.")
    arch = infer_checkpoint_architecture(checkpoint_path)
    if int(arch["vocab_size"]) != len(tokens):
        raise ValueError(f"Checkpoint-vocabulary size mismatch: checkpoint={arch['vocab_size']} vocab={len(tokens)}")
    model = FixedVocabNNLM(vocab_size=int(arch["vocab_size"]), hidden_size=int(arch["hidden_size"]), num_layers=int(arch["num_layers"]))
    _, state = _checkpoint_state(checkpoint_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint state_dict is not NNLM-compatible. missing={missing}; unexpected={unexpected}")
    import os
    if os.environ.get("CAPR_CUDNN_OFF") == "1":
        torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if str(device).lower() == "cuda" and torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    bad = [name for name, p in model.state_dict().items() if not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(
            f"Checkpoint contains non-finite weights ({bad[:3]}); sampling blocked. "
            "Retrain/export the checkpoint or rerun the previous round.")
    token_to_idx = {t: i for i, t in enumerate(tokens)}
    bos = token_to_idx[bos_token]
    eos = token_to_idx[eos_token]
    rows = []
    with torch.no_grad():
        for i in range(int(n)):
            cur = bos
            out_tokens: list[str] = []
            hidden = model.init_states(1, dev)
            terminated = False
            for step in range(int(max_len)):
                x_idx = torch.tensor([[cur]], dtype=torch.long, device=dev)
                x = torch.nn.functional.one_hot(x_idx, num_classes=len(tokens)).float()
                logits, hidden = model(x, hidden)
                logits = logits[0, -1, :] / max(float(temperature), 1e-3)
                # Keep the first emitted token non-EOS to avoid trivial empty strings.
                if step < int(min_len):
                    logits[eos] = -1e9
                prob = torch.softmax(logits, dim=0)
                if not torch.isfinite(prob).all() or float(prob.sum().detach().cpu()) <= 0:
                    raise RuntimeError("Non-finite RNN sampling probabilities. Check checkpoint/vocabulary compatibility.")
                cur = int(torch.multinomial(prob, 1).item())
                if cur == eos:
                    terminated = True
                    break
                tok = tokens[cur]
                if tok == bos_token:
                    continue
                out_tokens.append(tok)
            smi = "".join(out_tokens).strip()
            can, err = canonicalize_smiles(smi)
            rows.append({
                "sample_id": f"R{i+1:06d}",
                "SMILES": smi,
                "canonical_smiles": can or "",
                "valid": can is not None,
                "unique": False,
                "failure_reason": err or "",
                "terminated_by_eos": bool(terminated),
                "sampling_mode": "original_tokenizer_hidden_state_sampling",
            })
    out = pd.DataFrame(rows)
    if len(out):
        seen = set()
        uniq = []
        for can in out["canonical_smiles"].astype(str):
            ok = bool(can) and can not in seen
            uniq.append(ok)
            if can:
                seen.add(can)
        out["unique"] = uniq
    return out
