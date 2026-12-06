# -*- coding: utf-8 -*-
"""RNN-based SMILES generator wrapper.

This is a thin integration layer around the user's `RNN_generation` module.
It exposes a stable API to the agent: `generate(n) -> List[str]`.

Notes
-----
* The underlying generator is *stochastic* (sampling), so results can change
  between runs.
* For reproducibility you can set `seed` in `RNNGenerator`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import sys
import random

import numpy as np

# Resolve the RNN backend located in the generation engine and make its parent
# directory importable before the backend module is loaded.
from capr_core.paths import GENERATION_SUITE
_RNN_PARENT = GENERATION_SUITE / "external"
if str(_RNN_PARENT) not in sys.path:
    sys.path.insert(0, str(_RNN_PARENT))


@dataclass
class RNNGenConfig:
    # Paths are resolved relative to project root.
    model_path: Path
    # A corpus used to rebuild the vocabulary / tokens (must match training).
    origin_corpus_path: Path
    # A CSV used as the "known" set for novelty checks (can be your seed set).
    known_smiles_csv: Path
    # Column index of SMILES in the known_smiles_csv.
    known_smiles_col_idx: int = 0
    # Optional seed for reproducibility.
    seed: Optional[int] = None


class RNNGenerator:
    def __init__(self, cfg: RNNGenConfig, work_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.work_dir = Path(work_dir) if work_dir is not None else Path("outputs")
        self.work_dir.mkdir(parents=True, exist_ok=True)

        # Lazy import so the project can still run in template-only mode even if
        # torch isn't installed.
        from RNN_generation.launcher_of_clm import generate as _rnn_generate

        self._rnn_generate = _rnn_generate

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            # If torch isn't available, the generator import will fail earlier.
            pass

    def generate(self, n: int, round_id: int = 0) -> List[str]:
        """Sample `n` SMILES strings with the integrated RNN model."""

        if self.cfg.seed is not None:
            # Make sampling stable across runs while still differing per round.
            self._set_seed(int(self.cfg.seed) + int(round_id))

        save_path = self.work_dir / f"rnn_generated_round{round_id:02d}.csv"

        # The upstream signature is:
        #   generate(n, idx, data_path, origin_path, model_path, saving_path)
        smiles = self._rnn_generate(
            n=int(n),
            idx=int(self.cfg.known_smiles_col_idx),
            data_path=str(self.cfg.known_smiles_csv),
            origin_path=str(self.cfg.origin_corpus_path),
            model_path=str(self.cfg.model_path),
            saving_path=str(save_path),
        )
        # Defensive: drop Nones and strip whitespace
        smiles = [s.strip() for s in smiles if s and str(s).strip()]
        return smiles

    def fine_tune_from_feedback(self, feedback_smiles: List[str], round_id: int, update_epochs: int = 2) -> str:
        """Fine-tune the bundled CLM RNN with CAPR-selected feedback SMILES.

        This method is deliberately conservative: it writes all intermediate CSV
        and model files under the current output directory, updates the generator
        model path only if training succeeds, and returns a status string for the
        agent log. If local torch/RNN training is unavailable, the caller can
        catch the exception and continue the CAPR ranking workflow.
        """
        feedback_smiles = [str(s).strip() for s in feedback_smiles if s and str(s).strip()]
        if not feedback_smiles:
            return "no_feedback_smiles"

        feedback_csv = self.work_dir / f"rnn_feedback_round{round_id:02d}.csv"
        with open(feedback_csv, "w", encoding="utf-8") as f:
            f.write("SMILES\n")
            for smi in feedback_smiles:
                f.write(smi + "\n")

        from RNN_generation.launcher_of_clm import train_clm

        model_prefix = self.work_dir / f"capr_feedback_rnn_round{round_id:02d}"
        train_clm(
            data_path=str(feedback_csv),
            smi_idx=0,
            model_name=str(model_prefix),
            epochs=max(1, int(update_epochs)),
            fq_saving=max(1, int(update_epochs)),
            model_path=str(self.cfg.model_path),
            pre_data_path=str(self.cfg.origin_corpus_path),
            pre_smi_idx=0,
            fine_tuning=True,
        )
        new_model = Path(str(model_prefix) + ".pth")
        if new_model.exists():
            self.cfg.model_path = new_model
            return f"rnn_feedback_trained:{new_model.name}"
        return "rnn_feedback_training_completed_but_model_not_found"

