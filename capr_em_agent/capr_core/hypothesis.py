# -*- coding: utf-8 -*-
"""hypothesis.py - LLM-driven design hypothesis generation for the agent loop.

After a search round, if an LLM key is available, ask the LLM to propose
1-3 concrete design hypotheses (molecular family, rationale, suggested
generation method / preference / constraint tweak) grounded in the run
history and (optionally) the literature index. Suggestions are validated and
saved to outputs/hypotheses.json. Pure-rule fallback when no key / API fails.

Run standalone:
    python -m agent.hypothesis --log outputs/agent_log.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from capr_core.llm_policy import LLMPolicy
from capr_core.literature_rag import LiteratureIndex

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

_HYP_SYSTEM = (
    "You are a computational chemist advising an energetic-materials design agent. "
    "Based ONLY on the run history and the literature snippets provided, propose "
    "1-3 concrete design hypotheses. Each hypothesis must contain: "
    "\"family\" (molecular family/strategy, <=60 chars), \"rationale\" "
    "(why it may improve Dv/Tdec/feasibility, grounded in the data), "
    "\"suggested_method\" (one of template/rnn/hybrid), "
    "\"suggested_preference\" (one of Dv_preferred/Balanced/Tdec_preferred), "
    "\"suggested_dv_min\" (number or null), \"suggested_tdec_min\" (number or null). "
    "Return STRICT JSON: {\"hypotheses\": [...]}. No extra text."
)


def _validate(hyp: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    family = str(hyp.get("family", "")).strip()
    if not family or len(family) > 120:
        return None
    method = str(hyp.get("suggested_method", "")).strip().lower()
    if method not in {"template", "rnn", "hybrid"}:
        method = "hybrid"
    pref = str(hyp.get("suggested_preference", "")).strip()
    if pref not in {"Dv_preferred", "Balanced", "Tdec_preferred"}:
        pref = "Balanced"
    out = {
        "family": family,
        "rationale": str(hyp.get("rationale", "")).strip()[:600],
        "suggested_method": method,
        "suggested_preference": pref,
    }
    for key in ("suggested_dv_min", "suggested_tdec_min"):
        v = hyp.get(key)
        try:
            out[key] = float(v) if v is not None else None
        except Exception:
            out[key] = None
    return out


def generate_hypotheses(
    run_log: Optional[Dict[str, Any]] = None,
    literature: Optional[LiteratureIndex] = None,
    llm: Optional[LLMPolicy] = None,
    n_hits: int = 4,
) -> Dict[str, Any]:
    """Returns {'status': ..., 'hypotheses': [...], 'error': ...}."""
    llm = llm or LLMPolicy()
    if not llm.available:
        return {"status": "skipped_no_api_key", "hypotheses": [], "error": None}

    if run_log is None:
        log_path = OUTPUT_DIR / "agent_log.json"
        try:
            run_log = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            run_log = None
    if not run_log:
        return {"status": "skipped_no_run_log", "hypotheses": [], "error": None}

    # Compress the run history into a compact digest.
    rounds = run_log.get("round_logs", [])
    digest_lines = [f"stop_reason={run_log.get('stop_reason')} rounds={len(rounds)}"]
    for r in rounds[-4:]:
        digest_lines.append(
            f"round{r.get('round')}: gen={r.get('generated_this_round')} "
            f"feasible={r.get('n_feasible')} ratio={r.get('feasible_ratio')} "
            f"topkDv={r.get('topk_avg_dv')} topkTdec={r.get('topk_avg_tdec')} "
            f"method={r.get('llm_suggestion', {}).get('generation_method') or '?'}"
        )
    digest = "\n".join(digest_lines)

    lit_txt = ""
    if literature is not None:
        try:
            hits = literature.search("high Dv Tdec energetic molecule design strategy", k=n_hits)
            if hits:
                lit_txt = "\n\nLiterature snippets:\n" + "\n---\n".join(
                    f"[{h.source}] {h.text[:400]}" for h in hits
                )
        except Exception:
            lit_txt = ""

    user = (
        "Recent search history:\n" + digest + lit_txt + "\n\n"
        "Propose design hypotheses to improve the next search round."
    )
    try:
        raw = llm.chat(
            [
                {"role": "system", "content": _HYP_SYSTEM},
                {"role": "user", "content": user},
            ],
            temperature=0.5,
        )
    except Exception as exc:
        return {"status": "failed_api", "hypotheses": [], "error": str(exc)}

    hyps: List[Dict[str, Any]] = []
    try:
        data = json.loads(raw)
    except Exception:
        # tolerate markdown fences
        m = raw.find("{")
        e = raw.rfind("}")
        if m == -1 or e == -1:
            return {"status": "failed_json", "hypotheses": [], "error": raw[:200]}
        try:
            data = json.loads(raw[m : e + 1])
        except Exception:
            return {"status": "failed_json", "hypotheses": [], "error": raw[:200]}
    for h in data.get("hypotheses", [])[:3]:
        v = _validate(h)
        if v:
            hyps.append(v)

    result = {"status": "ok" if hyps else "failed_empty", "hypotheses": hyps, "error": None}
    try:
        (OUTPUT_DIR / "hypotheses.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass
    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(OUTPUT_DIR / "agent_log.json"))
    ap.add_argument("--no-lit", action="store_true")
    args = ap.parse_args()
    lit = None if args.no_lit else LiteratureIndex()
    res = generate_hypotheses(lit=lit)
    print(json.dumps(res, ensure_ascii=False, indent=2))
