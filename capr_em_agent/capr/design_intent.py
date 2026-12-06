"""Design-intent parsing and the interactive design-form contract.

When a user asks for structures inside the conversation, the language model
extracts the parameters they explicitly stated. The result is merged with the
same defaults used by the Design Studio and returned as a form schema that the
browser renders as an interactive card, so the user can confirm or adjust the
backend, preference, quantity and constraints before any generation starts.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

# Defaults kept identical to the right-hand Design Studio panel.
DEFAULT_PARAMS: Dict[str, Any] = {
    "generation_method": "rnn",
    "preference_mode": "Balanced",
    "required_n": 50,
    "max_rounds": 6,
    "batch_size": 0,
    "sascore_max": 7.0,
    "dv_min": 8500.0,
    "dv_max": None,
    "tdec_min": 200.0,
    "tdec_max": None,
    "n_scan_points": 501,
    "feedback_fraction": 0.50,
    "w_low": 0.33,
    "w_high": 0.67,
    "feedback_training": False,
}

# Field metadata used by the browser to build the form card.
FIELD_SCHEMA: List[Dict[str, Any]] = [
    {"key": "generation_method", "label": "Generation backend", "type": "select",
     "options": [
         {"value": "rnn", "label": "RNN"},
         {"value": "vae", "label": "VAE"},
         {"value": "transformer", "label": "Transformer"},
         {"value": "template", "label": "Reaction templates"},
         {"value": "hybrid", "label": "Hybrid (RNN + templates)"},
     ]},
    {"key": "preference_mode", "label": "Preference mode", "type": "select",
     "options": [
         {"value": "Balanced", "label": "Balanced"},
         {"value": "Dv_preferred", "label": "Dv preferred"},
         {"value": "Tdec_preferred", "label": "Tdec preferred"},
     ]},
    {"key": "required_n", "label": "Number of molecules", "type": "number", "min": 1, "step": 1},
    {"key": "max_rounds", "label": "Max rounds / batches", "type": "number", "min": 1, "step": 1},
    {"key": "batch_size", "label": "Batch size (0 = auto)", "type": "number", "min": 0, "step": 1},
    {"key": "sascore_max", "label": "SAScore max", "type": "number", "min": 0, "step": 0.1},
    {"key": "dv_min", "label": "Dv min (m s-1)", "type": "number", "step": 1},
    {"key": "dv_max", "label": "Dv max (optional)", "type": "number", "step": 1, "optional": True},
    {"key": "tdec_min", "label": "Tdec min (\u00b0C)", "type": "number", "step": 1},
    {"key": "tdec_max", "label": "Tdec max (optional)", "type": "number", "step": 1, "optional": True},
    {"key": "n_scan_points", "label": "CAPR scan points", "type": "number", "min": 10, "step": 1},
    {"key": "feedback_fraction", "label": "Feedback fraction", "type": "number", "min": 0, "max": 1, "step": 0.01},
    {"key": "w_low", "label": "w low", "type": "number", "step": 0.01},
    {"key": "w_high", "label": "w high", "type": "number", "step": 0.01},
    {"key": "feedback_training", "label": "Feedback training", "type": "bool"},
]

_INTEGER_KEYS = {"required_n", "max_rounds", "batch_size", "n_scan_points"}
_FLOAT_KEYS = {"sascore_max", "dv_min", "dv_max", "tdec_min", "tdec_max",
               "feedback_fraction", "w_low", "w_high"}
_BOOL_KEYS = {"feedback_training"}
_VALID_METHODS = {"rnn", "vae", "transformer", "template", "hybrid"}
_VALID_PREFS = {"Balanced", "Dv_preferred", "Tdec_preferred"}

_SYSTEM = (
    "You parse a user request for energetic-molecule design into structured "
    "parameters. Return one JSON object of the form "
    '{"is_design": true, "params": {"generation_method": "rnn", '
    '"preference_mode": "Balanced", "required_n": 50, "max_rounds": 6, '
    '"batch_size": 0, "sascore_max": 7.0, "dv_min": 8500.0, "dv_max": null, '
    '"tdec_min": 200.0, "tdec_max": null, "n_scan_points": 501, '
    '"feedback_fraction": 0.5, "w_low": 0.33, "w_high": 0.67, '
    '"feedback_training": false}, "note": "short sentence"}\n'
    "Set is_design to true only when the user wants new structures generated. "
    "Include only parameters the user explicitly stated; use null for optional "
    "bounds they did not mention. Do not invent values. Keep the note under 25 "
    "words and write it in the user's language."
)


def _coerce(key: str, value: Any) -> Any:
    if value is None:
        return None
    try:
        if key in _INTEGER_KEYS:
            return int(value)
        if key in _FLOAT_KEYS:
            return float(value)
        if key in _BOOL_KEYS:
            return bool(value)
    except (TypeError, ValueError):
        return None
    return value


def _sanitize(raw: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key, value in raw.items():
        if key not in DEFAULT_PARAMS:
            continue
        clean[key] = _coerce(key, value)
    if clean.get("generation_method") not in _VALID_METHODS:
        clean.pop("generation_method", None)
    if clean.get("preference_mode") not in _VALID_PREFS:
        clean.pop("preference_mode", None)
    return clean


def merge_defaults(stated: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(DEFAULT_PARAMS)
    for key, value in stated.items():
        if value is not None:
            merged[key] = value
    return merged


def _fallback_intent(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in (
        "design", "generate", "molecule", "structure", "\u5206\u5b50", "\u8bbe\u8ba1", "\u751f\u6210"))


def parse_design_request(llm: Any, message: str) -> Optional[Dict[str, Any]]:
    """Return a form payload when the message is a design request, else None."""
    stated: Dict[str, Any] = {}
    note = ""
    is_design = False
    try:
        parsed = llm.complete_json([
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": message},
        ])
        is_design = bool(parsed.get("is_design"))
        stated = _sanitize(parsed.get("params") or {})
        note = str(parsed.get("note") or "")
    except Exception:
        is_design = _fallback_intent(message)

    if not is_design:
        return None

    params = merge_defaults(stated)
    if not note:
        note = ("Confirm the backend, preference, quantity and constraints, "
                "then run the design.")
    return {
        "kind": "design_form",
        "params": params,
        "form": FIELD_SCHEMA,
        "note": note,
    }
