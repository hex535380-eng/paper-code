# -*- coding: utf-8 -*-
"""Candidate generation backends for the agent.

Supports three modes:
    - template: reaction-template expansion (deterministic given seeds)
    - rnn:      RNN sampling (stochastic)
    - hybrid:   half template + half rnn per round
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .reaction_template_generator import TemplateGenerator
from .rnn_generator import RNNGenerator, RNNGenConfig


@dataclass
class GeneratorConfig:
    method: str = "template"  # template | rnn | hybrid

    # Template generator
    seed_csv: Optional[Path] = None
    template_num_generations: int = 3
    template_mw_upper: float = 600.0

    # RNN generator
    rnn_model_path: Optional[Path] = None
    rnn_origin_corpus_path: Optional[Path] = None
    rnn_known_smiles_csv: Optional[Path] = None
    rnn_seed: Optional[int] = None


class CandidateGenerator:
    def __init__(self, cfg: GeneratorConfig, output_dir: Path) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.method = (cfg.method or "template").lower().strip()
        if self.method not in {"template", "rnn", "hybrid"}:
            raise ValueError(f"Unknown generation method: {cfg.method}")

        # Build every backend that the config provides. The initial `method`
        # selects the first batch source, but the LLM policy layer may switch
        # between template / rnn / hybrid at runtime via set_method().
        # ---- template backend ----
        self.template_smiles: List[str] = []
        self.template_gen = None
        if cfg.seed_csv is not None:
            self.template_gen = TemplateGenerator(
                seed_csv=cfg.seed_csv,
                num_generations=int(cfg.template_num_generations),
                mw_upper=float(cfg.template_mw_upper),
                # None (default) -> non-deterministic, so consecutive searches
                # propose different molecules; an int reproduces a given run.
                random_seed=cfg.rnn_seed,
            )
            self.template_smiles = self.template_gen.generate_candidates()
            self._template_cursor = 0

        # ---- rnn backend (lazy) ----
        # The RNN backend imports torch, which may be unavailable or broken on
        # the user's machine. Keep it lazy so template-only runs never touch
        # torch: the generator is created on first use (set_method / next_batch
        # with rnn or hybrid, or apply_preference_feedback).
        self.rnn: Optional[RNNGenerator] = None
        self._rnn_attempted = False

        # If the initial method needs the RNN backend but torch is broken /
        # missing, degrade gracefully to template right away (with a notice)
        # instead of crashing on the first round.
        if self.method in {"rnn", "hybrid"} and not self._ensure_rnn():
            if self.template_gen is not None:
                print(
                    "[CandidateGenerator] RNN backend unavailable (torch not importable on this machine). "
                    "Auto-degraded to 'template' generation. "
                    "Fix/install torch to enable rnn/hybrid generation."
                )
                self.method = "template"
            else:
                raise RuntimeError(
                    "generation_method='rnn'/'hybrid' but RNN backend unavailable "
                    "and no template seed_csv was provided for fallback."
                )

    def _ensure_rnn(self) -> bool:
        """Create the RNN backend on demand. Returns True when available.

        Never raises: if torch is missing/broken or config paths are absent,
        returns False so the caller can keep the current (template) backend.
        """
        if self.rnn is not None:
            return True
        if self._rnn_attempted:
            return False
        self._rnn_attempted = True
        cfg = self.cfg
        if not (cfg.rnn_model_path and cfg.rnn_origin_corpus_path and cfg.rnn_known_smiles_csv):
            return False
        try:
            self.rnn = RNNGenerator(
                RNNGenConfig(
                    model_path=cfg.rnn_model_path,
                    origin_corpus_path=cfg.rnn_origin_corpus_path,
                    known_smiles_csv=cfg.rnn_known_smiles_csv,
                    seed=cfg.rnn_seed,
                ),
                work_dir=self.output_dir,
            )
            return True
        except Exception:
            self.rnn = None
            return False

    def set_method(self, method: str) -> bool:
        """Switch the active generation backend at runtime (LLM-policy driven).

        Returns False when the target backend is unavailable or invalid; the
        caller then keeps the current method (rule fallback).
        """
        m = (method or "").lower().strip()
        if m not in {"template", "rnn", "hybrid"}:
            return False
        if m in {"template", "hybrid"} and self.template_gen is None:
            return False
        if m in {"rnn", "hybrid"} and not self._ensure_rnn():
            return False
        self.method = m
        return True

    def _next_template_batch(self, n: int) -> List[str]:
        if n <= 0:
            return []
        start = self._template_cursor
        end = min(start + n, len(self.template_smiles))
        batch = self.template_smiles[start:end]
        self._template_cursor = end
        return batch

    def next_batch(self, round_id: int, batch_size: int) -> List[str]:
        """Return a *new* batch of candidate SMILES for this round."""
        batch_size = int(batch_size)
        if batch_size <= 0:
            return []

        if self.method == "template":
            return self._next_template_batch(batch_size)

        if self.method == "rnn":
            if not self._ensure_rnn():
                # Defensive fallback: degrade to template instead of crashing.
                if self.template_gen is None:
                    raise RuntimeError("RNN backend unavailable and no template fallback")
                self.method = "template"
                return self._next_template_batch(batch_size)
            return self.rnn.generate(batch_size, round_id=round_id)

        # hybrid
        if not self._ensure_rnn():
            # Defensive fallback: degrade to full template instead of crashing.
            if self.template_gen is None:
                raise RuntimeError("RNN backend unavailable and no template fallback")
            self.method = "template"
            return self._next_template_batch(batch_size)
        n_template = batch_size // 2
        n_rnn = batch_size - n_template
        out = []
        out.extend(self._next_template_batch(n_template))
        out.extend(self.rnn.generate(n_rnn, round_id=round_id))
        # Deduplicate while preserving order
        seen = set()
        uniq = []
        for s in out:
            if s not in seen:
                uniq.append(s)
                seen.add(s)
        return uniq

    def apply_preference_feedback(self, feedback_smiles: List[str], round_id: int, update_epochs: int = 2) -> str:
        """Optionally pass CAPR-selected SMILES back to the RNN backend.

        For template-only generation there is no trainable backend, so this is a
        transparent no-op. For RNN/hybrid, RNNGenerator will write a feedback CSV
        and attempt a short local fine-tuning step when enabled by AgentConfig.
        """
        if self.method not in {"rnn", "hybrid"} or not self._ensure_rnn():
            return "template_backend_no_feedback_training"
        return self.rnn.fine_tune_from_feedback(feedback_smiles, round_id=round_id, update_epochs=update_epochs)

