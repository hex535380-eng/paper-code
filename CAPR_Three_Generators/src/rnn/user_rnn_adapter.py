from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.molecule_utils import canonicalize_smiles
from src.rnn.fixed_vocab_trainer import train_fixed_vocab_rnn, sample_fixed_vocab_rnn, infer_checkpoint_architecture
from src.utils.io import ensure_dir

BASE = Path(__file__).resolve().parents[2]
BACKEND_ROOT = BASE / "external" / "RNN_generation"
INCOMING_RAR = BASE / "external" / "_incoming" / "RNN_generation(3).rar"
ADAPTER_CONFIG = BASE / "external" / "user_rnn_backend_config.json"

DEFAULT_CHECKPOINT = BACKEND_ROOT / "record" / "gutl-0050-12.2942.pth"
DEFAULT_GUACAMOL = BACKEND_ROOT / "data" / "guacamol_train.csv"

REQUIRED_FILES = {
    "configs.py": "Configuration file",
    "launcher_of_clm.py": "RNN generation launcher",
    "data/guacamol_train.csv": "GuacaMol pretraining corpus used for fixed vocabulary reconstruction",
    "data/emsmiles.csv": "Energetic-domain SMILES corpus",
    "models/clm_rnn.py": "Character language model RNN",
    "models/reg_rnn.py": "Regularized RNN module",
    "record/gutl-0050-12.2942.pth": "Pretrained GuacaMol checkpoint",
}

OPTIONAL_FIXED_API = {
    "record/guacamol_tokens.json": "Saved GuacaMol token order, if available",
    "record/guacamol_vocab.json": "Saved GuacaMol vocabulary, if available",
}


def backend_status() -> dict[str, Any]:
    files = []
    n_found = 0
    for rel, desc in REQUIRED_FILES.items():
        exists = (BACKEND_ROOT / rel).exists()
        n_found += int(exists)
        files.append({"path": rel, "description": desc, "exists": exists, "required": True})
    for rel, desc in OPTIONAL_FIXED_API.items():
        exists = (BACKEND_ROOT / rel).exists()
        files.append({"path": rel, "description": desc, "exists": exists, "required": False})
    arch = None
    arch_error = None
    if DEFAULT_CHECKPOINT.exists():
        try:
            arch = infer_checkpoint_architecture(DEFAULT_CHECKPOINT)
        except Exception as exc:
            arch_error = str(exc)
    return {
        "backend_root": str(BACKEND_ROOT),
        "archive_present": INCOMING_RAR.exists(),
        "archive_path": str(INCOMING_RAR),
        "ready": n_found == len(REQUIRED_FILES),
        "n_found": n_found,
        "n_required": len(REQUIRED_FILES),
        "files": files,
        "checkpoint_architecture": arch,
        "checkpoint_architecture_error": arch_error,
        "fixed_vocab_mode": "Original RNN_generation tokenizer and hidden-state sampler; target-only fine-tuning corpus; no scaffold replay samples",
    }


def require_backend() -> None:
    status = backend_status()
    if not status["ready"]:
        missing = [f["path"] for f in status["files"] if f.get("required") and not f["exists"]]
        raise FileNotFoundError(
            "The original RNN_generation backend is not ready. Extract external/_incoming/RNN_generation(3).rar "
            "into external/RNN_generation first. Missing files: " + str(missing)
        )


def smiles_from_corpus_file(corpus_file: str | Path) -> list[str]:
    p = Path(corpus_file)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        for col in ["canonical_smiles", "SMILES", "smiles", "Smiles"]:
            if col in df.columns:
                return [s for s in df[col].astype(str).tolist() if s and s.lower() != "nan"]
        return [s for s in df.iloc[:, 0].astype(str).tolist() if s and s.lower() != "nan"]
    rows = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and line.lower() != "smiles":
            rows.append(line.split()[0])
    return rows


def prepare_finetune_corpus(smiles: list[str], out_dir: str | Path, prefix: str = "rnn_finetune") -> dict[str, Any]:
    """Save the target-only fine-tuning corpus.

    No GuacaMol rows are appended to this corpus. GuacaMol is used only by the
    fixed-vocabulary manager to reconstruct the checkpoint-compatible token space.
    """
    out_dir = ensure_dir(out_dir)
    rows, seen = [], set()
    for i, s in enumerate(smiles, start=1):
        can, _ = canonicalize_smiles(s)
        if can and can not in seen:
            rows.append({"id": f"FT{i:06d}", "SMILES": can, "canonical_smiles": can, "source": prefix})
            seen.add(can)
    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{prefix}_target_only_corpus.csv"
    smi_path = out_dir / f"{prefix}_target_only_corpus.smi"
    backend_csv_path = out_dir / f"{prefix}_backend_target_only.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    smi_path.write_text("\n".join(df["canonical_smiles"].astype(str).tolist()) + ("\n" if len(df) else ""), encoding="utf-8")
    pd.DataFrame({"SMILES": df["canonical_smiles"].astype(str).tolist()}).to_csv(backend_csv_path, index=False, encoding="utf-8-sig")
    return {
        "csv": str(csv_path),
        "smi": str(smi_path),
        "backend_csv": str(backend_csv_path),
        "smi_idx": 0,
        "n_smiles": len(df),
        "mode": "target_only_fixed_vocab",
    }


def _load_launcher_module():
    require_backend()
    parent = str(BACKEND_ROOT.parent)
    backend = str(BACKEND_ROOT)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    if backend not in sys.path:
        sys.path.insert(0, backend)
    import importlib
    return importlib.import_module("RNN_generation.launcher_of_clm")


def _load_command_config() -> dict[str, Any]:
    if ADAPTER_CONFIG.exists():
        try:
            return json.loads(ADAPTER_CONFIG.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _format_cmd(template: list[str], mapping: dict[str, Any]) -> list[str]:
    return [str(x).format(**mapping) for x in template]


def _run_subprocess(cmd: list[str], cwd: Path, log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(cmd) + "\n")
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, text=True)
        log.write(f"\n[exit_code] {proc.returncode}\n")
        return int(proc.returncode)


def _call_fixed_api_if_available(func: Callable, kwargs: dict[str, Any]):
    sig = inspect.signature(func)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return func(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return func(**filtered)


@dataclass
class RNNRunResult:
    checkpoint: str
    vocab: str | None
    corpus_csv: str
    corpus_smi: str
    backend_log: str
    mode: str




class UserRNNAdapter:
    """Fixed-vocabulary adapter for the uploaded RNN_generation backend.

    GuacaMol is used for pretraining/checkpoint vocabulary reconstruction only.
    Template products and CAPR feedback molecules remain the only fine-tuning corpus.
    """

    def __init__(self, allow_builtin_fallback: bool = False):
        # Kept for backward compatibility with older forms; ignored by strict scientific mode.
        self.allow_builtin_fallback = False
        self.status = backend_status()
        self.last_training_smiles: list[str] = []

    def finetune(self, smiles: list[str], out_dir: str | Path, params: dict[str, Any] | None = None, progress: Callable[[str], None] | None = None) -> RNNRunResult:
        params = params or {}
        out_dir = ensure_dir(out_dir)
        self.last_training_smiles = list(smiles or [])
        corpus = prepare_finetune_corpus(smiles, out_dir / "rnn_corpus", prefix=params.get("corpus_prefix", "template_finetune"))
        checkpoint_in = Path(params.get("checkpoint_in") or params.get("base_checkpoint") or DEFAULT_CHECKPOINT)
        guacamol_csv = Path(params.get("guacamol_csv") or DEFAULT_GUACAMOL)
        checkpoint_out = out_dir / "checkpoint_fixed_vocab_user_rnn.pth"
        vocab_out_dir = out_dir / "fixed_vocab"
        log_path = out_dir / "user_rnn_fixed_vocab_call.log"
        log_path.write_text(
            "Strict original-token User RNN adapter log\n"
            f"target_fine_tune_smiles={corpus.get('n_smiles')}\n"
            f"target_only_backend_csv={corpus.get('backend_csv')}\n"
            f"checkpoint_in={checkpoint_in}\n"
            f"guacamol_vocab_source={guacamol_csv}\n"
            "GuacaMol rows are NOT appended to the fine-tuning corpus.\n"
            "Scaffold replay sampling is disabled; failures are raised as errors.\n",
            encoding="utf-8",
        )
        mapping = {
            "python": sys.executable,
            "backend": str(BACKEND_ROOT),
            "launcher": str(BACKEND_ROOT / "launcher_of_clm.py"),
            "corpus_csv": corpus["csv"],
            "corpus_smi": corpus["smi"],
            "backend_csv": corpus["backend_csv"],
            "data_path": corpus["backend_csv"],
            "smi_idx": str(corpus.get("smi_idx", 0)),
            "out_dir": str(out_dir),
            "checkpoint_in": str(checkpoint_in),
            "checkpoint_out": str(checkpoint_out),
            "vocab_path": str(vocab_out_dir / "fixed_guacamol_vocab.json"),
            "guacamol_csv": str(guacamol_csv),
            "epochs": str(params.get("epochs", params.get("epochs_per_round", 1))),
            "batch_size": str(params.get("batch_size", 128)),
            "lr": str(params.get("lr", 1e-4)),
            "device": str(params.get("device", "cpu")),
        }

        # Command mode for an explicitly upgraded original backend.
        cfg = _load_command_config()
        if cfg.get("fixed_vocab_finetune_command"):
            require_backend()
            cmd = _format_cmd(cfg["fixed_vocab_finetune_command"], mapping)
            if progress:
                progress("Calling configured fixed-vocabulary RNN fine-tuning command")
            rc = _run_subprocess(cmd, BACKEND_ROOT, log_path)
            if rc != 0:
                raise RuntimeError(f"Fixed-vocabulary RNN fine-tuning command failed. See {log_path}")
            ckpt = Path(mapping["checkpoint_out"])
            vocab = Path(mapping["vocab_path"])
            return RNNRunResult(str(ckpt), str(vocab) if vocab.exists() else None, corpus["csv"], corpus["smi"], str(log_path), "user_command_fixed_vocab")

        # Import mode if the original launcher has been extended with fixed-vocab APIs.
        if self.status["ready"]:
            try:
                launcher = _load_launcher_module()
                for name in ["train_clm_with_fixed_vocab", "finetune_with_fixed_vocab", "train_fixed_vocab"]:
                    if hasattr(launcher, name) and callable(getattr(launcher, name)):
                        if progress:
                            progress(f"Calling RNN_generation.launcher_of_clm.{name}")
                        ret = _call_fixed_api_if_available(getattr(launcher, name), {
                            "data_path": corpus["backend_csv"],
                            "smi_idx": int(corpus.get("smi_idx", 0)),
                            "vocab_path": mapping["vocab_path"],
                            "guacamol_csv": str(guacamol_csv),
                            "checkpoint_in": str(checkpoint_in),
                            "checkpoint_out": str(checkpoint_out),
                            "epochs": int(params.get("epochs", params.get("epochs_per_round", 1))),
                            "batch_size": int(params.get("batch_size", 128)),
                            "lr": float(params.get("lr", 1e-4)),
                            "device": params.get("device", "cpu"),
                            "out_dir": str(out_dir),
                        })
                        ckpt = Path(ret) if isinstance(ret, (str, Path)) and Path(ret).exists() else checkpoint_out
                        return RNNRunResult(str(ckpt), mapping["vocab_path"], corpus["csv"], corpus["smi"], str(log_path), f"user_import_{name}")
            except Exception as exc:
                if not self.allow_builtin_fallback:
                    # Fall through to the internal fixed-vocab bridge, not to the old train_clm().
                    log_path.write_text(log_path.read_text(encoding="utf-8") + f"\nOriginal fixed API unavailable: {exc}\n", encoding="utf-8")
                elif progress:
                    progress(f"Original fixed API unavailable; attempting internal fixed-vocab bridge: {exc}")

        # Internal fixed-vocabulary bridge. It uses the uploaded checkpoint architecture
        # and trains only on the target template/feedback corpus.
        if checkpoint_in.exists() and guacamol_csv.exists():
            if progress:
                progress("Using strict original-token RNN bridge: original tokenizer + target-only fine-tuning")
            result = train_fixed_vocab_rnn(
                corpus_file=corpus["backend_csv"],
                out_dir=out_dir / "fixed_vocab_bridge",
                checkpoint_in=checkpoint_in,
                guacamol_csv=guacamol_csv,
                epochs=int(params.get("epochs", params.get("epochs_per_round", 1))),
                batch_size=int(params.get("batch_size", 128)),
                lr=float(params.get("lr", 1e-4)),
                device=params.get("device", "cpu"),
                progress=progress,
            )
            return RNNRunResult(result["checkpoint"], result["vocab"], corpus["csv"], corpus["smi"], str(log_path), "strict_original_token_bridge")

        require_backend()
        raise RuntimeError("Strict RNN mode could not start because checkpoint or GuacaMol corpus is missing. No demo model is used.")

    def sample(self, checkpoint: str, vocab: str | None, out_dir: str | Path, params: dict[str, Any] | None = None, progress: Callable[[str], None] | None = None) -> pd.DataFrame:
        params = params or {}
        out_dir = ensure_dir(out_dir)
        log_path = out_dir / "user_rnn_sampling_call.log"
        log_path.write_text("Strict original-token User RNN sampling log\n", encoding="utf-8")
        n = int(params.get("sample_n", params.get("n", 500)))
        temperature = float(params.get("temperature", 0.9))
        strict = str(params.get("strict_user_rnn", "false")).lower() in {"1", "true", "yes", "on"}
        cfg = _load_command_config()
        mapping = {
            "python": sys.executable,
            "backend": str(BACKEND_ROOT),
            "launcher": str(BACKEND_ROOT / "launcher_of_clm.py"),
            "checkpoint": str(checkpoint),
            "vocab_path": str(vocab or ""),
            "out_dir": str(out_dir),
            "output_csv": str(out_dir / "rnn_sampled_smiles.csv"),
            "n": str(n),
            "temperature": str(temperature),
            "device": str(params.get("device", "cpu")),
        }

        def _finalize(df: pd.DataFrame, mode: str) -> pd.DataFrame:
            out = normalize_sampled_smiles(df, n=n)
            if 'sampling_mode' not in out.columns:
                out['sampling_mode'] = mode
            valid_n = int(out['valid'].sum()) if 'valid' in out.columns and len(out) else 0
            (out_dir / "sampling_diagnostics.json").write_text(json.dumps({
                "mode": mode,
                "requested_n": n,
                "returned_n": int(len(out)),
                "valid_n": valid_n,
                "strict_user_rnn": strict,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            out.to_csv(out_dir / "rnn_sampled_smiles.csv", index=False, encoding="utf-8-sig")
            return out

        try:
            if cfg.get("fixed_vocab_generate_command"):
                require_backend()
                cmd = _format_cmd(cfg["fixed_vocab_generate_command"], mapping)
                if progress:
                    progress("Calling configured fixed-vocabulary RNN generation command")
                rc = _run_subprocess(cmd, BACKEND_ROOT, log_path)
                if rc != 0:
                    raise RuntimeError(f"Fixed-vocabulary RNN generation command failed. See {log_path}")
                output_csv = Path(mapping["output_csv"])
                if output_csv.exists():
                    return _finalize(pd.read_csv(output_csv), "user_command_fixed_vocab")

            # If the external launcher has a fixed-vocabulary generation API, use it.
            if self.status["ready"]:
                try:
                    launcher = _load_launcher_module()
                    for name in ["generate_from_checkpoint", "generate_clm_with_fixed_vocab", "generate_fixed_vocab"]:
                        if hasattr(launcher, name) and callable(getattr(launcher, name)):
                            if progress:
                                progress(f"Calling RNN_generation.launcher_of_clm.{name}")
                            ret = _call_fixed_api_if_available(getattr(launcher, name), {
                                "checkpoint_path": str(checkpoint),
                                "checkpoint": str(checkpoint),
                                "vocab_path": str(vocab),
                                "n_samples": n,
                                "n": n,
                                "temperature": temperature,
                                "output_csv": mapping["output_csv"],
                                "out_dir": str(out_dir),
                                "device": params.get("device", "cpu"),
                            })
                            if isinstance(ret, pd.DataFrame):
                                return _finalize(ret, f"user_import_{name}")
                            if isinstance(ret, (list, tuple)):
                                return _finalize(pd.DataFrame({"SMILES": list(ret)}), f"user_import_{name}")
                            if isinstance(ret, (str, Path)) and Path(ret).exists():
                                p = Path(ret)
                                df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.DataFrame({"SMILES": p.read_text(encoding="utf-8", errors="ignore").splitlines()})
                                return _finalize(df, f"user_import_{name}")
                except Exception as exc:
                    log_path.write_text(log_path.read_text(encoding="utf-8") + f"\nExternal fixed-vocab generation API unavailable: {exc}\n", encoding="utf-8")
                    if progress:
                        progress(f"External fixed-vocab generation API unavailable; continuing with internal bridge: {exc}")

            # Internal fixed-vocabulary sampling from the checkpoint produced above.
            if vocab and Path(vocab).exists() and Path(checkpoint).exists():
                if progress:
                    progress("Sampling with strict original-token RNN bridge")
                out = sample_fixed_vocab_rnn(
                    checkpoint_path=checkpoint,
                    vocab_path=vocab,
                    n=n,
                    temperature=temperature,
                    device=params.get("device", "cpu"),
                )
                return _finalize(out, "strict_original_token_bridge")

            raise RuntimeError("No strict original-token RNN sampler is available. Check checkpoint and vocab paths.")
        except Exception as exc:
            log_path.write_text(log_path.read_text(encoding="utf-8") + f"\nSampling failed in strict mode: {exc}\n", encoding="utf-8")
            raise


def normalize_sampled_smiles(df: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["sample_id", "SMILES", "canonical_smiles", "valid", "unique", "failure_reason"])
    smiles_col = None
    for c in ["SMILES", "smiles", "generated", "Generated_SMILES", "canonical_smiles"]:
        if c in df.columns:
            smiles_col = c
            break
    if smiles_col is None:
        smiles_col = df.columns[0]
    rows, seen = [], set()
    for i, raw in enumerate(df[smiles_col].tolist(), start=1):
        if n is not None and i > n * 3:
            break
        s = "" if pd.isna(raw) else str(raw).strip()
        can, err = canonicalize_smiles(s)
        valid = can is not None
        unique = bool(valid and can not in seen)
        if valid:
            seen.add(can)
        rows.append({"sample_id": f"R{i:06d}", "SMILES": s, "canonical_smiles": can or "", "valid": valid, "unique": unique, "failure_reason": err or ""})
    out = pd.DataFrame(rows)
    if n is not None and len(out) > n:
        out = out.head(n).copy()
    return out
