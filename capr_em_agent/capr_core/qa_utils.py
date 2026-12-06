# -*- coding: utf-8 -*-
"""Natural-language prompt parser for the CAPR-EM Agent.

The parser is intentionally lightweight. Exact numeric values supplied through
the application interface can override these parsed values.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .agent_core import AgentConfig


def _find_number_after_keywords(text: str, keywords: List[str]) -> Optional[float]:
    for kw in keywords:
        patterns = [
            kw + r"[^\d\-]*([<>]=?)?\s*(-?\d+(?:\.\d+)?)",
            r"([<>]=?)?\s*(-?\d+(?:\.\d+)?)\s*[^\w]{0,4}" + kw,
        ]
        for pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                nums = [g for g in m.groups() if g and re.match(r"^-?\d", g)]
                if nums:
                    try:
                        return float(nums[-1])
                    except ValueError:
                        pass
    return None


# Direction-aware bound parsing: "Dv < 8000", "7000-8000",
# "between 7000 and 8000" -> a (lo, hi) tuple.
_LT_RE = re.compile(
    r"(?:below|under|less than|at most|no more than|<=|<)\s*(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_GT_RE = re.compile(
    r"(?:above|over|greater than|at least|no less than|>=|>)\s*(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_RANGE_TILDE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:~|[-–])\s*(\d+(?:\.\d+)?)")
_RANGE_BETWEEN_RE = re.compile(
    r"between\s*(\d+(?:\.\d+)?)\s*(?:and|~|-)\s*(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def _find_bounds(text: str, keywords: List[str]) -> Tuple[Optional[float], Optional[float]]:
    """Return (lo, hi) for the first keyword region with directional numbers.

    Only the 30 characters immediately after the keyword are considered, so a
    neighboring property (e.g. "SAScore < 7, Dv > 8500") cannot contaminate the
    parse. A bare number after the keyword is treated as a lower bound
    (e.g. "Dv 9000" -> lo=9000).
    """
    for kw in keywords:
        for m in re.finditer(kw, text, flags=re.IGNORECASE):
            after = text[m.end(): m.end() + 30]
            rng = _RANGE_BETWEEN_RE.search(after)
            if rng:
                a, b = float(rng.group(1)), float(rng.group(2))
                return (min(a, b), max(a, b))
            rng = _RANGE_TILDE_RE.search(after)
            if rng:
                a, b = float(rng.group(1)), float(rng.group(2))
                return (min(a, b), max(a, b))
            lo = hi = None
            g = _LT_RE.search(after)
            if g:
                hi = float(g.group(1))
            g = _GT_RE.search(after)
            if g:
                lo = float(g.group(1))
            if lo is not None or hi is not None:
                return (lo, hi)
            bare = re.search(r"^\s*(\d+(?:\.\d+)?)", after)
            if bare:
                return (float(bare.group(1)), None)
    return (None, None)


def _find_int(patterns: List[str], text: str) -> Optional[int]:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return int(float(m.group(1)))
            except Exception:
                pass
    return None


def _find_float(patterns: List[str], text: str) -> Optional[float]:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return None


def _parse_preference_mode(text: str) -> Tuple[str, str]:
    t = text.lower()
    if re.search(r"dv[-_\s]*preferred|dv\s*preference|detonation\s*velocity\s*preferred", t):
        return "Dv_preferred", "Parsed preference mode: Dv_preferred."
    if re.search(
        r"tdec[-_\s]*preferred|tdec\s*preference|thermal\s*stability\s*preferred|"
        r"decomposition\s*temperature\s*preferred",
        t,
    ):
        return "Tdec_preferred", "Parsed preference mode: Tdec_preferred."
    if re.search(r"balanced|balance", t):
        return "Balanced", "Parsed preference mode: Balanced."
    return "Balanced", "No explicit preference mode found; using Balanced."


def parse_question_to_config(text: str) -> Tuple[AgentConfig, List[str]]:
    text = (text or "").strip()
    reasoning: List[str] = []

    # Defaults.
    required_n = 50
    batch_size = 0  # auto: 2 x seed-set size
    max_rounds = 6
    sascore_max: Optional[float] = 7.0
    dv_min: Optional[float] = 8500.0
    tdec_min: Optional[float] = 200.0
    dv_max: Optional[float] = None
    tdec_max: Optional[float] = None
    n_scan_points = 501
    w_low = 0.33
    w_high = 0.67
    feedback_fraction = 0.50
    feedback_training = False
    generation_method = "rnn"
    rnn_seed: Optional[int] = None
    from_hmx_baseline = False

    # Target count: scan every number and skip property thresholds, which are
    # directly preceded by a comparator. A number is treated as a count when it
    # is followed by a count quantifier, a molecule keyword, or end of sentence.
    m_n = None
    for cand in re.finditer(r"\d+", text):
        pre = text[max(0, cand.start() - 8): cand.start()]
        if re.search(r"[<>=]|between|~|[-–]", pre):
            continue
        after = text[cand.end(): cand.end() + 32]
        if re.match(r"\s*(?:mol|molecules?|candidates?|structures?|compounds?)", after, flags=re.IGNORECASE):
            m_n = cand
            break
        if re.search(r"smiles|molecular|molecules?|compounds?|candidates?|structures?", after, flags=re.IGNORECASE):
            m_n = cand
            break
        if re.match(r"^[\s,.;!?]*$", after) or not after:
            m_n = cand
            break
    if m_n:
        required_n = max(1, int(m_n.group(0)))
        reasoning.append(f"Parsed target number: required_n = {required_n}.")
    else:
        val = _find_int([r"required[_\s-]*n\s*[=:]?\s*(\d+)", r"top\s*(\d+)"], text)
        if val is not None:
            required_n = val
            reasoning.append(f"Parsed required_n = {required_n}.")
        else:
            reasoning.append(f"No explicit target number found; using required_n = {required_n}.")

    val = _find_int(
        [r"batch[_\s-]*size\s*[=:]?\s*(\d+)", r"generate[-_\s]*per[-_\s]*round\s*[=:]?\s*(\d+)"],
        text,
    )
    if val is not None:
        batch_size = val
        reasoning.append(f"Parsed per-round generation size: batch_size = {batch_size}.")
    else:
        reasoning.append("No batch_size found; using auto batch_size = 2 x initial seed-set size.")

    val = _find_int(
        [r"max(?:imum)?[_\s-]*rounds?\s*[=:]?\s*(\d+)", r"rounds?\s*[=:]?\s*(\d+)"],
        text,
    )
    if val is not None:
        max_rounds = val
        reasoning.append(f"Parsed max_rounds = {max_rounds}.")
    else:
        reasoning.append(f"No max_rounds found; using max_rounds = {max_rounds}.")

    dv_lo, dv_hi = _find_bounds(text, [r"Dv", r"D_v", r"detonation velocity"])
    if dv_lo is not None:
        dv_min = dv_lo
        reasoning.append(f"Parsed hard lower bound: Dv >= {dv_min}.")
    if dv_hi is not None:
        dv_max = dv_hi
        reasoning.append(f"Parsed hard upper bound: Dv <= {dv_max}.")
        if dv_lo is None:
            dv_min = None
            reasoning.append("Upper bound given without a lower bound; cleared the default Dv >= 8500.")
    if dv_lo is None and dv_hi is None:
        reasoning.append(f"No Dv threshold found; using default Dv >= {dv_min}.")

    td_lo, td_hi = _find_bounds(
        text,
        [r"Tdec", r"T_dec", r"decomposition temperature", r"thermal decomposition"],
    )
    if td_lo is not None:
        tdec_min = td_lo
        reasoning.append(f"Parsed hard lower bound: Tdec >= {tdec_min}.")
    if td_hi is not None:
        tdec_max = td_hi
        reasoning.append(f"Parsed hard upper bound: Tdec <= {tdec_max}.")
        if td_lo is None:
            tdec_min = None
            reasoning.append("Upper bound given without a lower bound; cleared the default Tdec >= 200.")
    if td_lo is None and td_hi is None:
        reasoning.append(f"No Tdec threshold found; using default Tdec >= {tdec_min}.")

    sa_val = _find_number_after_keywords(
        text, [r"SAScore", r"SA score", r"synthetic accessibility"]
    )
    if sa_val is not None:
        sascore_max = sa_val
        reasoning.append(f"Parsed hard upper bound: SAScore <= {sascore_max}.")
    else:
        reasoning.append(f"No SAScore threshold found; using default SAScore <= {sascore_max}.")

    pref, msg = _parse_preference_mode(text)
    reasoning.append(msg)

    val = _find_int(
        [r"n[_\s-]*scan[_\s-]*points\s*[=:]?\s*(\d+)", r"scan\s*points\s*[=:]?\s*(\d+)"],
        text,
    )
    if val is not None:
        n_scan_points = val
        reasoning.append(f"Parsed n_scan_points = {n_scan_points}.")

    val = _find_float([r"w[_\s-]*low\s*[=:]?\s*(0?\.\d+|1(?:\.0+)?)"], text)
    if val is not None:
        w_low = val
        reasoning.append(f"Parsed w_low = {w_low}.")
    val = _find_float([r"w[_\s-]*high\s*[=:]?\s*(0?\.\d+|1(?:\.0+)?)"], text)
    if val is not None:
        w_high = val
        reasoning.append(f"Parsed w_high = {w_high}.")

    val = _find_float(
        [r"feedback[_\s-]*fraction\s*[=:]?\s*(0?\.\d+|1(?:\.0+)?)"],
        text,
    )
    if val is not None:
        feedback_fraction = val
        reasoning.append(f"Parsed feedback_fraction = {feedback_fraction}.")

    if re.search(r"feedback\s*training|fine[-_\s]*tune|closed[-_\s]*loop", text, flags=re.IGNORECASE):
        feedback_training = True
        reasoning.append("Parsed feedback_training = True.")

    if re.search(r"\bhybrid\b", text, flags=re.IGNORECASE):
        generation_method = "hybrid"
        reasoning.append("Parsed generation backend: hybrid.")
    elif re.search(r"\btemplate\b|reaction\s*template", text, flags=re.IGNORECASE):
        generation_method = "template"
        reasoning.append("Parsed generation backend: reaction template.")
    elif re.search(r"\brnn\b|language\s*model", text, flags=re.IGNORECASE):
        generation_method = "rnn"
        reasoning.append("Parsed generation backend: RNN.")
    else:
        reasoning.append("No generator keyword found; using RNN.")

    seed = _find_int([r"seed\s*[=:]?\s*(\d+)", r"random\s*seed\s*[=:]?\s*(\d+)"], text)
    if seed is not None:
        rnn_seed = seed
        reasoning.append(f"Parsed rnn_seed = {rnn_seed}.")

    if re.search(r"HMX", text, flags=re.IGNORECASE):
        from_hmx_baseline = True
        reasoning.append("Detected HMX baseline language; current hard thresholds remain explicit.")

    cfg = AgentConfig(
        required_n=required_n,
        batch_size=batch_size,
        max_rounds=max_rounds,
        sascore_max=sascore_max,
        dv_min=dv_min,
        tdec_min=tdec_min,
        dv_max=dv_max,
        tdec_max=tdec_max,
        preference_mode=pref,
        n_scan_points=n_scan_points,
        w_low=w_low,
        w_high=w_high,
        feedback_fraction=feedback_fraction,
        feedback_training=feedback_training,
        generation_method=generation_method,
        rnn_seed=rnn_seed,
        from_hmx_baseline=from_hmx_baseline,
    )

    reasoning.append("[Final AgentConfig]")
    reasoning.append(
        f"required_n={cfg.required_n}, batch_size={cfg.batch_size or 'auto(2x seed)'}, max_rounds={cfg.max_rounds}"
    )
    reasoning.append(
        f"constraints: SAScore={cfg.sascore_max}, Dv={cfg.dv_min}"
        + (f", Dv<={cfg.dv_max}" if cfg.dv_max is not None else "")
        + f", Tdec={cfg.tdec_min}"
        + (f", Tdec<={cfg.tdec_max}" if cfg.tdec_max is not None else "")
        + f"; preference={cfg.preference_mode}"
    )
    reasoning.append(
        f"CAPR scan: n_scan_points={cfg.n_scan_points}, w_low={cfg.w_low}, w_high={cfg.w_high}, "
        f"feedback_fraction={cfg.feedback_fraction}"
    )
    return cfg, reasoning
