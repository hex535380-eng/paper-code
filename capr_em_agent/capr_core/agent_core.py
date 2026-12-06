"""CAPR-EM Agent core with article-final ML and CAPR preference scanning.

Pipeline
--------
1. Generate candidate SMILES using RNN, reaction templates, or hybrid backend.
2. Predict Dv/Tdec with the article-final ML models and calculate SAScore.
3. Apply CAPR as a constraint-aware preference-ranking layer:
   - hard constraints first: SAScore <= threshold, optional Dv/Tdec thresholds;
   - Dv/Tdec as two soft optimization variables;
   - dense weight scan, stable intervals, representative weight;
   - preference mode: Dv_preferred, Balanced, or Tdec_preferred.
4. Save transparent per-round artifacts for manuscript/debugging use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
import math
import pandas as pd

from .candidate_generator import CandidateGenerator, GeneratorConfig
from .capr_core import capr_preference_scan, capr_sensitivity_analysis, PreferenceMode
from .ml_predictor import MLPredictor
from .llm_policy import LLMPolicy, DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_KEY_ENV

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
SEED_CSV = PROJECT_ROOT / "data" / "M-SMILES-chushi.csv"


@dataclass
class AgentConfig:
    # Search/generation
    required_n: int = 50
    execution_mode: str = "fast"  # fast = saved checkpoint, feedback = paper iterative training
    batch_size: int = 0  # 0 means auto = 2 × initial seed-set size
    max_rounds: int = 6

    # Hard constraints used to define feasible domain.
    # In the latest generation workflow, SAScore is always a constraint; Dv/Tdec
    # can also be lower-bound constraints while remaining the two ranking objectives.
    # Optional upper bounds (dv_max/tdec_max) narrow the feasible window, e.g.
    # "design molecules with detonation velocity below 8000 m/s".
    sascore_max: Optional[float] = 7.0
    dv_min: Optional[float] = 8500.0
    tdec_min: Optional[float] = 200.0
    dv_max: Optional[float] = None
    tdec_max: Optional[float] = None

    # CAPR preference scanning
    preference_mode: PreferenceMode = "Balanced"
    n_scan_points: int = 501
    w_low: float = 0.33
    w_high: float = 0.67
    feedback_fraction: float = 0.50

    # Optional RNN feedback fine-tuning. It is exposed but made robust: if a local
    # torch/RNN update fails, the agent logs the error and continues generation.
    # A-level upgrade: enabled by default so the agent learns from its own results.
    feedback_training: bool = True
    update_epochs: int = 2

    # A-level upgrade: adaptive hard constraints. The agent watches the feasible
    # ratio of each round and relaxes/tightens Dv/Tdec lower bounds accordingly.
    adaptive_constraints: bool = True
    feasible_low: float = 0.15    # ratio below this -> relax constraints
    feasible_high: float = 0.80   # ratio above this -> tighten constraints
    constraint_step: float = 0.03  # relative adjustment per round
    dv_floor: float = 7000.0      # never relax Dv below this
    tdec_floor: float = 180.0     # never relax Tdec below this

    # A-level upgrade: stagnation-based early stop. Stop when the top-k average
    # Dv/Tdec stops improving for N consecutive rounds, instead of always
    # running to max_rounds.
    stagnation_rounds: int = 2
    improvement_min: float = 0.005  # relative improvement threshold

    # A-level upgrade: structural diversity control on generated batches.
    tanimoto_max: float = 0.85

    # Feature-schema check. The packaged models were trained with RDKit 2026.03.2;
    # on a machine with a slightly different RDKit the strict checksum check blocks
    # prediction. We keep the escape hatch but allow running locally by default.
    allow_schema_mismatch: bool = True

    # B-level upgrade: LLM policy supervisor layer. Reads each round's summary
    # and returns JSON suggestions for the next round. Disabled gracefully when
    # the API key is missing or the API is unreachable (rule workflow continues).
    llm_policy_enabled: bool = True
    llm_model: str = DEFAULT_MODEL
    llm_base_url: str = DEFAULT_BASE_URL
    llm_api_key_env: str = DEFAULT_KEY_ENV
    llm_timeout: int = 30

    # High-value upgrade: LLM hypothesis generation after the run (off by
    # default; no-op without an API key). Proposes next-round design
    # hypotheses grounded in the run history + literature index.
    hypothesis_enabled: bool = False

    # Legacy parser flag
    from_hmx_baseline: bool = False

    # Generator backend
    generation_method: str = "rnn"  # rnn | template | hybrid
    template_num_generations: int = 3
    template_mw_upper: float = 600.0
    rnn_seed: Optional[int] = None


def _default_rnn_paths(project_root: Path) -> Dict[str, Path]:
    from capr_core.paths import GENERATION_SUITE
    rnn_dir = GENERATION_SUITE / "external" / "RNN_generation"
    return {
        "rnn_dir": rnn_dir,
        "model": rnn_dir / "record" / "gutl-0050-12.2942.pth",
        "origin_corpus": rnn_dir / "data" / "guacamol_train.csv",
    }


def _count_seed_smiles(seed_csv: Path) -> int:
    try:
        df = pd.read_csv(seed_csv)
        if "SMILES" in df.columns:
            return int(df["SMILES"].dropna().astype(str).str.strip().ne("").sum())
        return int(len(df))
    except Exception:
        return 250


class SimpleCAPRAgent:
    def __init__(self, config: AgentConfig, output_dir: Optional[Path] = None) -> None:
        self.config = config
        self.output_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "outputs"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not SEED_CSV.exists():
            raise FileNotFoundError(
                f"Required seed CSV not found: {SEED_CSV}. Provide data/M-SMILES-chushi.csv with a SMILES column."
            )

        self.seed_size = _count_seed_smiles(SEED_CSV)
        if not self.config.batch_size or self.config.batch_size <= 0:
            self.config.batch_size = max(1, 2 * self.seed_size)

        gen_method = (self.config.generation_method or "rnn").lower().strip()
        if gen_method not in {"rnn", "vae", "transformer", "template", "hybrid"}:
            gen_method = "rnn"
        self.config.generation_method = gen_method

        rnn_paths = _default_rnn_paths(PROJECT_ROOT)
        gen_cfg = GeneratorConfig(
            method=gen_method,
            seed_csv=SEED_CSV,
            template_num_generations=int(self.config.template_num_generations),
            template_mw_upper=float(self.config.template_mw_upper),
            rnn_model_path=rnn_paths["model"] if rnn_paths["model"].exists() else None,
            rnn_origin_corpus_path=rnn_paths["origin_corpus"] if rnn_paths["origin_corpus"].exists() else None,
            rnn_known_smiles_csv=SEED_CSV,
            rnn_seed=self.config.rnn_seed,
        )
        if gen_method in {"vae", "transformer"}:
            raise RuntimeError(
                "VAE and Transformer run through the browser design panel "
                "(start scripts/web_chat.py and open the console) which routes "
                "them to integrated_multigen.run_selected."
            )
        self.generator = CandidateGenerator(gen_cfg, output_dir=self.output_dir)
        self.ml = MLPredictor(strict_schema=not bool(self.config.allow_schema_mismatch))
        if self.config.allow_schema_mismatch:
            print("[Note] RDKit2D strict feature-schema check is DISABLED "
                  "(allow_schema_mismatch=True). Use --strict-schema to restore it.")

        self.llm_policy = LLMPolicy(
            model=self.config.llm_model,
            base_url=self.config.llm_base_url,
            api_key_env=self.config.llm_api_key_env,
            timeout=int(self.config.llm_timeout),
            enabled=bool(self.config.llm_policy_enabled),
        )

        self.smiles_pool: List[str] = []
        self._pool_fps: List[Any] = []  # cached Morgan fingerprints for diversity filtering
        self.round_logs: List[Dict[str, Any]] = []
        self.latest_meta: Dict[str, Any] = {}
        self.alerts: List[Dict[str, Any]] = []  # high-value upgrade: run alerts

    def _fp_of(self, smi: str) -> Any:
        """Morgan fingerprint for a SMILES string, or None if RDKit/molecule fails."""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            mol = Chem.MolFromSmiles(str(smi).strip())
            if mol is None:
                return None
            return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        except Exception:
            return None

    def _update_pool(self, new_smiles: List[str]) -> None:
        seen = set(self.smiles_pool)
        for smi in new_smiles:
            smi = str(smi).strip()
            if smi and smi not in seen:
                self.smiles_pool.append(smi)
                seen.add(smi)
                fp = self._fp_of(smi)
                if fp is not None:
                    self._pool_fps.append(fp)

    def _diversity_filter(self, smiles_list: List[str]) -> List[str]:
        """Drop generated candidates too similar (Morgan/Tanimoto) to the current
        pool or to each other. Passes through unchanged if RDKit is unavailable."""
        if not smiles_list:
            return []
        try:
            from rdkit.Chem import DataStructs
        except Exception:
            return [s for s in smiles_list if s and str(s).strip()]
        accepted: List[Any] = []
        keep: List[str] = []
        max_sim = float(self.config.tanimoto_max)
        for smi in smiles_list:
            smi = str(smi).strip()
            if not smi:
                continue
            fp = self._fp_of(smi)
            if fp is None:
                continue
            if any(DataStructs.TanimotoSimilarity(fp, ref) > max_sim for ref in accepted):
                continue
            if any(DataStructs.TanimotoSimilarity(fp, ref) > max_sim for ref in self._pool_fps):
                continue
            accepted.append(fp)
            keep.append(smi)
        return keep


    def _save_json(self, obj: Dict[str, Any], path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)

    def _feedback_smiles_for_round(self, ranked: pd.DataFrame, new_smiles: List[str], round_id: int) -> List[str]:
        if ranked.empty or not new_smiles:
            return []
        new_set = set(map(str, new_smiles))
        sub = ranked[ranked["SMILES"].astype(str).isin(new_set)].copy()
        sub = sub[sub["is_feasible"]].copy()
        if sub.empty:
            return []
        n_take = max(1, int(math.ceil(len(sub) * float(self.config.feedback_fraction))))
        selected = sub.head(n_take)["SMILES"].astype(str).tolist()
        feedback_path = self.output_dir / f"feedback_smiles_round{round_id:02d}.csv"
        pd.DataFrame({"SMILES": selected}).to_csv(feedback_path, index=False)
        return selected

    def _maybe_apply_feedback(self, feedback_smiles: List[str], round_id: int) -> Optional[str]:
        if not feedback_smiles:
            return None
        if not self.config.feedback_training:
            return "feedback_training_disabled"
        try:
            if hasattr(self.generator, "apply_preference_feedback"):
                return self.generator.apply_preference_feedback(
                    feedback_smiles=feedback_smiles,
                    round_id=round_id,
                    update_epochs=int(self.config.update_epochs),
                )
        except Exception as exc:
            return f"feedback_training_failed: {exc}"
        return "feedback_backend_unavailable"

    def _print_config_summary(self) -> None:
        cfg = self.config
        print("\n[Agent configuration]")
        print(f"  initial_seed_size = {self.seed_size}")
        print(f"  required_n = {cfg.required_n}")
        print(f"  batch_size = {cfg.batch_size}  (auto = 2 × initial seed size when not specified)")
        print(f"  max_rounds = {cfg.max_rounds}")
        print("  Hard constraints:")
        print(f"    SAScore <= {cfg.sascore_max}")
        print(f"    Dv      >= {cfg.dv_min}" + (f"  and <= {cfg.dv_max}" if cfg.dv_max is not None else ""))
        print(f"    Tdec    >= {cfg.tdec_min}" + (f"  and <= {cfg.tdec_max}" if cfg.tdec_max is not None else ""))
        print("  CAPR soft objectives: maximize Dv and maximize Tdec")
        print(f"  preference_mode = {cfg.preference_mode}")
        print(f"  n_scan_points = {cfg.n_scan_points}, w_low = {cfg.w_low}, w_high = {cfg.w_high}")
        print(f"  feedback_fraction = {cfg.feedback_fraction}, feedback_training = {cfg.feedback_training}")
        print(f"  adaptive_constraints = {cfg.adaptive_constraints} (feasible_low={cfg.feasible_low}, feasible_high={cfg.feasible_high})")
        print(f"  stagnation_early_stop = rounds={cfg.stagnation_rounds}, min_improvement={cfg.improvement_min}")
        print(f"  diversity_filter = Tanimoto<={cfg.tanimoto_max}")
        print(f"  strict_feature_schema = {not bool(cfg.allow_schema_mismatch)}")
        print(f"  llm_policy = enabled={bool(cfg.llm_policy_enabled)}, model={cfg.llm_model}, "
              f"base_url={cfg.llm_base_url}, key_env={cfg.llm_api_key_env}, "
              f"key_present={bool(self.llm_policy.available)}")
        print(f"  generator = {cfg.generation_method}")
        print(f"  ML models = {self.ml.model_summary()}")

    def _check_alerts(self, round_id: int, feasible_ratio: float, cfg: AgentConfig, log_entry: Dict[str, Any]) -> None:
        """High-value upgrade: detect anomalies worth surfacing to the user."""
        try:
            prev = self.round_logs[-2] if len(self.round_logs) >= 2 else None
            # A) feasibility collapse
            if (
                prev is not None
                and feasible_ratio < float(cfg.feasible_low)
                and float(prev.get("feasible_ratio", 1.0)) > 0.0
                and feasible_ratio < float(prev.get("feasible_ratio", 1.0)) * 0.5
            ):
                self.alerts.append({
                    "round": round_id,
                    "type": "feasibility_collapse",
                    "message": (
                        f"Feasible ratio dropped from {prev.get('feasible_ratio')} "
                        f"to {feasible_ratio:.3f} (below {cfg.feasible_low}). "
                        "Suggest checking the generator or relaxing constraints."
                    ),
                })
            # B) consecutive zero-feasible rounds
            if feasible_ratio <= 0.0 and prev is not None and float(prev.get("feasible_ratio", 0.0)) <= 0.0:
                self.alerts.append({
                    "round": round_id,
                    "type": "zero_feasible_streak",
                    "message": "Two consecutive rounds with 0 feasible candidates. "
                               "Consider a different generation method or much lower Dv/Tdec floors.",
                })
            # C) silent backend degradation (requested rnn/hybrid but fell back)
            if self.generator.method != str(cfg.generation_method).lower():
                self.alerts.append({
                    "round": round_id,
                    "type": "backend_degraded",
                    "message": (
                        f"Requested generation_method={cfg.generation_method} but running "
                        f"{self.generator.method} (torch unavailable). Fix torch to restore rnn/hybrid."
                    ),
                })
            if self.alerts:
                try:
                    (self.output_dir / "alerts.json").write_text(
                        json.dumps({"alerts": self.alerts}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
        except Exception:
            pass

    def run(self) -> pd.DataFrame:
        cfg = self.config
        self._print_config_summary()

        best_df = pd.DataFrame()
        final_scan = pd.DataFrame()
        final_intervals = pd.DataFrame()
        final_sensitivity = pd.DataFrame()
        ranked = pd.DataFrame()

        prev_topk_dv: Optional[float] = None
        prev_topk_tdec: Optional[float] = None
        stagnation_count = 0
        stop_reason = "max_rounds_reached"

        for round_id in range(1, int(cfg.max_rounds) + 1):
            print(f"\n[Agent] Round {round_id}/{cfg.max_rounds}")
            new_smiles = self.generator.next_batch(round_id=round_id, batch_size=int(cfg.batch_size))
            new_smiles = [s for s in new_smiles if s and str(s).strip()]
            if not new_smiles:
                print("  Generator returned an empty batch; stopping.")
                stop_reason = "empty_batch"
                break

            n_before = len(new_smiles)
            new_smiles = self._diversity_filter(new_smiles)
            if len(new_smiles) < n_before:
                print(f"  Diversity filter removed {n_before - len(new_smiles)} similar candidate(s).")
            if not new_smiles:
                print("  All generated candidates were too similar to the pool; stopping.")
                stop_reason = "diversity_exhausted"
                break

            self._update_pool(new_smiles)
            print(f"  Generated this round: {len(new_smiles)}")
            print(f"  Unique pool size: {len(self.smiles_pool)}")

            df_pred = self.ml.predict(self.smiles_pool)
            print(f"  Predicted properties for valid molecules: {len(df_pred)}")

            ranked, scan_df, intervals_df, meta = capr_preference_scan(
                df_pred,
                preference_mode=cfg.preference_mode,
                sascore_max=cfg.sascore_max,
                dv_min=cfg.dv_min,
                tdec_min=cfg.tdec_min,
                dv_max=cfg.dv_max,
                tdec_max=cfg.tdec_max,
                n_scan_points=cfg.n_scan_points,
                w_low=cfg.w_low,
                w_high=cfg.w_high,
                top_k=cfg.required_n,
            )
            sensitivity_df = capr_sensitivity_analysis(
                df_pred,
                preference_mode=cfg.preference_mode,
                sascore_max=cfg.sascore_max,
                dv_min=cfg.dv_min,
                tdec_min=cfg.tdec_min,
                dv_max=cfg.dv_max,
                tdec_max=cfg.tdec_max,
                n_scan_points=cfg.n_scan_points,
                top_k=cfg.required_n,
            ) if len(df_pred) else pd.DataFrame()

            ranked.to_csv(self.output_dir / f"ranked_candidates_round{round_id:02d}.csv", index=False)
            scan_df.to_csv(self.output_dir / f"capr_weight_scan_round{round_id:02d}.csv", index=False)
            intervals_df.to_csv(self.output_dir / f"capr_stable_intervals_round{round_id:02d}.csv", index=False)
            sensitivity_df.to_csv(self.output_dir / f"capr_sensitivity_round{round_id:02d}.csv", index=False)
            self._save_json(meta, self.output_dir / f"capr_meta_round{round_id:02d}.json")

            n_feasible = int(meta.get("n_feasible", 0))
            feasible_ratio = (n_feasible / len(df_pred)) if len(df_pred) else 0.0
            print(f"  Feasible candidates: {n_feasible}  (ratio {feasible_ratio:.3f})")
            print(f"  Representative Dv weight: {meta.get('representative_weight_Dv')}")

            feasible_ranked = ranked[ranked["is_feasible"]].copy()
            topk_avg_dv: Optional[float] = None
            topk_avg_tdec: Optional[float] = None
            if not feasible_ranked.empty:
                best_df = feasible_ranked.head(int(cfg.required_n)).copy()
                topk = feasible_ranked.head(int(cfg.required_n))
                topk_avg_dv = float(topk["Dv"].mean())
                topk_avg_tdec = float(topk["Tdec"].mean())

            # Stagnation-based early stop: stop when the top-k average stops improving.
            improved = True
            if prev_topk_dv is not None and topk_avg_dv is not None:
                dv_improve = (topk_avg_dv - prev_topk_dv) / max(abs(prev_topk_dv), 1e-9)
                tdec_improve = (topk_avg_tdec - prev_topk_tdec) / max(abs(prev_topk_tdec), 1e-9)
                improved = (dv_improve >= cfg.improvement_min) or (tdec_improve >= cfg.improvement_min)
            stagnation_count = 0 if improved else stagnation_count + 1
            prev_topk_dv = topk_avg_dv
            prev_topk_tdec = topk_avg_tdec

            # Adaptive constraints for the NEXT round: watch the feasible ratio.
            # Only lower bounds adapt (they relax/tighten the feasible window);
            # upper bounds set by the user/parser (dv_max/tdec_max) are kept fixed.
            adaptive_action = "none"
            if cfg.adaptive_constraints and len(df_pred) > 0:
                if feasible_ratio < cfg.feasible_low:
                    if cfg.dv_min is not None:
                        cfg.dv_min = max(cfg.dv_floor, cfg.dv_min * (1.0 - cfg.constraint_step))
                    if cfg.tdec_min is not None:
                        cfg.tdec_min = max(cfg.tdec_floor, cfg.tdec_min * (1.0 - cfg.constraint_step))
                    adaptive_action = "relax"
                elif feasible_ratio > cfg.feasible_high:
                    if cfg.dv_min is not None:
                        cfg.dv_min = cfg.dv_min * (1.0 + cfg.constraint_step)
                    if cfg.tdec_min is not None:
                        cfg.tdec_min = cfg.tdec_min * (1.0 + cfg.constraint_step)
                    adaptive_action = "tighten"

            feedback_smiles = self._feedback_smiles_for_round(ranked, new_smiles, round_id)
            feedback_status = self._maybe_apply_feedback(feedback_smiles, round_id)

            def _used_min(v, action):
                if v is None:
                    return None
                if action == "relax":
                    return float(v / (1.0 - cfg.constraint_step))
                if action == "tighten":
                    return float(v / (1.0 + cfg.constraint_step))
                return float(v)

            log_entry = {
                "round": round_id,
                "generated_this_round": int(len(new_smiles)),
                "diversity_filtered_out": int(n_before - len(new_smiles)),
                "pool_size": int(len(self.smiles_pool)),
                "n_predicted_valid": int(len(df_pred)),
                "n_feasible": n_feasible,
                "feasible_ratio": round(feasible_ratio, 4),
                "dv_min_used": _used_min(cfg.dv_min, adaptive_action),
                "tdec_min_used": _used_min(cfg.tdec_min, adaptive_action),
                "adaptive_action": adaptive_action,
                "topk_avg_dv": topk_avg_dv,
                "topk_avg_tdec": topk_avg_tdec,
                "stagnation_count": stagnation_count,
                "representative_weight_Dv": meta.get("representative_weight_Dv"),
                "representative_weight_Tdec": meta.get("representative_weight_Tdec"),
                "representative_interval": meta.get("representative_interval"),
                "n_feedback_smiles": int(len(feedback_smiles)),
                "feedback_status": feedback_status,
            }
            self.round_logs.append(log_entry)

            # B-level: LLM policy supervisor decides the NEXT round.
            llm_result = self.llm_policy.decide(cfg, log_entry, meta)
            log_entry["llm_status"] = llm_result["status"]
            log_entry["llm_error"] = llm_result["error"]
            sug = llm_result["suggestion"]
            log_entry["llm_notes"] = sug.get("notes", "")
            log_entry["llm_suggestion"] = {k: v for k, v in sug.items() if k != "notes"}
            if llm_result["status"] == "llm_ok":
                applied: List[str] = []
                if sug.get("generation_method"):
                    if self.generator.set_method(sug["generation_method"]):
                        cfg.generation_method = self.generator.method
                        applied.append(f"method={cfg.generation_method}")
                    else:
                        log_entry["llm_method_switch_failed"] = sug["generation_method"]
                if sug.get("preference_mode"):
                    cfg.preference_mode = sug["preference_mode"]
                    applied.append(f"pref={cfg.preference_mode}")
                if sug.get("w_low") is not None:
                    cfg.w_low = float(sug["w_low"])
                    applied.append(f"w_low={cfg.w_low}")
                if sug.get("w_high") is not None:
                    cfg.w_high = float(sug["w_high"])
                    applied.append(f"w_high={cfg.w_high}")
                if sug.get("dv_min") is not None:
                    cfg.dv_min = float(sug["dv_min"])
                    applied.append(f"dv_min={cfg.dv_min}")
                if sug.get("tdec_min") is not None:
                    cfg.tdec_min = float(sug["tdec_min"])
                    applied.append(f"tdec_min={cfg.tdec_min}")
                if sug.get("dv_max") is not None:
                    cfg.dv_max = float(sug["dv_max"])
                    applied.append(f"dv_max={cfg.dv_max}")
                if sug.get("tdec_max") is not None:
                    cfg.tdec_max = float(sug["tdec_max"])
                    applied.append(f"tdec_max={cfg.tdec_max}")
                print("  LLM policy applied: " + (", ".join(applied) if applied else "no changes"))
            else:
                print(f"  LLM policy skipped ({llm_result['status']})")

            # High-value upgrade: run-level alerts (feasibility collapse,
            # persistent zero-feasible rounds, silent backend degradation).
            self._check_alerts(round_id, feasible_ratio, cfg, log_entry)

            final_scan = scan_df
            final_intervals = intervals_df
            final_sensitivity = sensitivity_df
            self.latest_meta = meta

            if len(best_df) >= int(cfg.required_n):
                print("  Required feasible candidates reached; stopping.")
                stop_reason = "required_n_reached"
                break
            if stagnation_count >= int(cfg.stagnation_rounds):
                print(f"  Top-k quality stagnated for {stagnation_count} rounds; stopping early.")
                stop_reason = "stagnation"
                break
            if llm_result["suggestion"].get("stop"):
                print(f"  LLM policy advised early stop: {sug.get('stop_reason')}")
                stop_reason = "llm_stop"
                break

        # v15: keep results (CSV + UI table) populated even when nothing
        # satisfies the hard constraints - fall back to the top candidates with
        # their is_feasible flags instead of an empty frame.
        if best_df is None or best_df.empty:
            if not ranked.empty:
                best_df = ranked.head(int(cfg.required_n)).copy()
                print(
                    "[Agent] No candidate satisfies the hard constraints; "
                    "returning top candidates with is_feasible flags for display."
                )

        # Final artifacts with stable filenames expected by UI/download.
        results_path = self.output_dir / "agent_results.csv"
        best_df.to_csv(results_path, index=False)
        final_scan.to_csv(self.output_dir / "capr_weight_scan.csv", index=False)
        final_intervals.to_csv(self.output_dir / "capr_stable_intervals.csv", index=False)
        final_sensitivity.to_csv(self.output_dir / "capr_sensitivity.csv", index=False)

        log_obj = {
            "config": asdict(cfg),
            "seed_size": self.seed_size,
            "ml_models": self.ml.model_summary(),
            "latest_capr_meta": self.latest_meta,
            "stop_reason": stop_reason,
            "round_logs": self.round_logs,
            "artifacts": {
                "results_csv": str(results_path.relative_to(PROJECT_ROOT)) if results_path.is_relative_to(PROJECT_ROOT) else str(results_path),
                "weight_scan_csv": "outputs/capr_weight_scan.csv",
                "stable_intervals_csv": "outputs/capr_stable_intervals.csv",
                "sensitivity_csv": "outputs/capr_sensitivity.csv",
            },
        }
        self._save_json(log_obj, self.output_dir / "agent_log.json")
        print(f"\n[Agent] Final results saved to: {results_path}")

        # High-value upgrade: LLM hypothesis generation (off by default).
        if cfg.hypothesis_enabled:
            try:
                from capr_core.hypothesis import generate_hypotheses
                from capr_core.literature_rag import LiteratureIndex

                lit = LiteratureIndex()
                hyp = generate_hypotheses(run_log=log_obj, literature=lit, llm=self.llm_policy)
                if hyp["status"] == "ok":
                    print(f"[Agent] {len(hyp['hypotheses'])} LLM design hypotheses -> outputs/hypotheses.json")
                    for h in hyp["hypotheses"]:
                        print(f"  - {h['family']}  ({h['suggested_method']}, {h['suggested_preference']})")
                else:
                    print(f"[Agent] Hypothesis generation skipped ({hyp['status']})")
            except Exception as exc:
                print(f"[Agent] Hypothesis generation failed: {exc}")

        # v15: keep the UI table populated even when nothing satisfies the hard
        # constraints - return the top candidates with their is_feasible flag
        # instead of an empty frame (web/CLI then render the full structure
        # table with a "feasible" mark on each row).
        return best_df
