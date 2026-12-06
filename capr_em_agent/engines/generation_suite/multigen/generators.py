"""Per-generator `generate_fn` factories for iterative CAPR active learning.

Each factory returns a callable  g(corpus, n) -> list[str]  that:
  * retrains / fine-tunes the generator on the current round corpus, then
  * returns `n` candidate SMILES strings (raw samples are canonicalized downstream).

Setup:
  - transformer and vae use configurable neural architectures (layers/dim/
    heads/top-k/KL-anneal), pretrained once and fine-tuned per round;
  - the RNN generator uses the original RNN_generation backend bridge
    (fixed vocabulary, target-only fine-tuning) so it can genuinely iterate;
  - SAScore is recorded as a diagnostic and is not a generation objective.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable, Optional



def make_generator(
    kind: str,
    models_dir: str | Path,
    epochs: int = 30,
    batch: int = 64,
    maxlen: int = 120,
    device: str = "cpu",
    temperature: float = 1.0,
    seed: int = 42,
    layers: int | None = None,
    dim: int | None = None,
    heads: int | None = None,
    top_k: int = 0,
    kl_beta_max: float = 1.0,
    kl_anneal_epochs: int = 10,
    pretrain_smiles: Optional[list] = None,
    pretrain_epochs: int = 0,
    cache: Optional[dict] = None,
    ft_lr: Optional[float] = None,
    preference: str = "Balanced",
) -> Callable[[list[str], int], list[str]]:
    models_dir = Path(models_dir)
    kind = str(kind).lower()
    if kind in ("transformer", "vae"):
        def _gpu_cleanup():
            import gc
            import torch
            gc.collect()
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        def _neural(corpus: list[str], n: int, capr_context=None) -> list[str]:
            from .neural import train_generate, fine_tune_from_cache
            if cache is not None:
                samples, _hist, _model, _tok = fine_tune_from_cache(
                    cache, corpus, n, epochs, batch, device, _neural.generation_temperature, seed,
                    ft_lr=ft_lr, top_k=top_k,
                )
            else:
                kwargs = dict(
                    layers=layers, dim=dim, heads=heads, top_k=top_k,
                    kl_beta_max=kl_beta_max, kl_anneal_epochs=kl_anneal_epochs,
                    pretrain_smiles=pretrain_smiles, pretrain_epochs=pretrain_epochs,
                )
                samples, _hist, _model, _tok = train_generate(
                    kind, corpus, n, epochs, batch, maxlen, seed, device, _neural.generation_temperature,
                    **kwargs,
                )
            del _model, _tok
            _gpu_cleanup()
            return list(samples)
        _neural.generation_temperature = float(temperature)
        return _neural

    if kind == "rnn":
        def _rnn(corpus: list[str], n: int, capr_context=None) -> list[str]:
            from src.rnn.user_rnn_adapter import UserRNNAdapter
            adapter = UserRNNAdapter(allow_builtin_fallback=False)
            tmp = Path(tempfile.mkdtemp(prefix="rnn_al_"))
            res = adapter.finetune(
                corpus, tmp / "finetune",
                params={"epochs": epochs, "batch_size": batch, "device": device,
                        "sample_n": n, "temperature": _rnn.generation_temperature},
            )
            df = adapter.sample(
                res.checkpoint, res.vocab, tmp / "sampling",
                params={"sample_n": n, "temperature": _rnn.generation_temperature, "device": device},
            )
            # Return the original raw attempt strings, not only valid/canonical
            # structures. Benchmark denominators must include invalid attempts.
            if "SMILES" in df.columns:
                return df["SMILES"].fillna("").astype(str).tolist()
            return df[df.columns[0]].fillna("").astype(str).tolist()
        _rnn.generation_temperature = float(temperature)
        return _rnn

    raise ValueError(f"Unknown generator kind: {kind}")
