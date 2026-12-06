# -*- coding: utf-8 -*-
"""B-level upgrade: LLM policy supervisor layer for the CAPR-EM Agent.

The LLM acts as a policy supervisor: after each round it reads a
structured summary of the run and returns JSON decisions for the NEXT round
(generation method, preference weights, constraints, early stop, notes).

Design guarantees
-----------------
- Zero retraining: ML predictors and the RNN generator are untouched. The LLM
  only reads logs and suggests parameters for the next round.
- Deterministic-safe: temperature=0, and every decision is sanitized against
  legal ranges; illegal / null values fall back to "keep current".
- Graceful degradation: a missing API key, network failure or bad JSON only
  produce a status string; the rule-based workflow always continues.
- Traceable: every suggestion and status is recorded into agent_log.json.

Only the Python standard library is used, so no new package install is needed.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

DEFAULT_BASE_URL = "https://api.deepseek.com"
# DeepSeek official model names (as of 2026): "deepseek-chat" (fast, general
# V3.x-class) and "deepseek-reasoner" (reasoning-optimized; slower but smarter
# for strategy/hypothesis tasks). "deepseek-v4-flash" is NOT a valid DeepSeek
# API model id and made every LLM call fail (silently degrading to the rule
# version) - that is why older builds felt "not smart".
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_KEY_ENV = "DEEPSEEK_API_KEY"
MODEL_ENV = "LLM_MODEL"          # optional env override, e.g. "deepseek-reasoner"
TIMEOUT_ENV = "LLM_TIMEOUT"      # optional env override in seconds

VALID_GENERATION_METHODS = {"rnn", "vae", "transformer", "template", "hybrid"}
VALID_PREFERENCE_MODES = {"Dv_preferred", "Balanced", "Tdec_preferred"}

SYSTEM_PROMPT = """You are the policy supervisor of CAPR-EM-Agent, an energetic-molecule design agent.
After every round you receive a structured JSON run summary containing: molecules generated this round,
deduplicated pool size, feasible candidate count and feasibility rate, current hard constraints
(dv_min/tdec_min), top-k mean Dv and Tdec, representative weight, current generation method and
preference mode.
Your goal: within the hard constraints (SAScore<=7, Dv/Tdec above their lower bounds), help the agent
find candidate molecules with better Dv and Tdec.

Output requirements (strictly enforced):
1. Output a single JSON object only. No other text, explanation, or markdown code block.
2. Field spec:
   - "generation_method": "rnn", "vae", "transformer", "template" or "hybrid"; use null when unsure (keep current value)
   - "preference_mode": "Dv_preferred", "Balanced" or "Tdec_preferred"; use null when unsure
   - "w_low": weight lower bound in [0, 0.5]; "w_high": weight upper bound in [0.5, 1]; null when unsure
   - "dv_min": Dv lower bound, not below 7000; "tdec_min": Tdec lower bound, not below 180; null when unsure
   - "stop": true/false; set true only when you are confident the search has converged
     (top-k shows no improvement over consecutive rounds, diversity exhausted)
   - "stop_reason": a short reason when stop=true, otherwise null
   - "notes": 1-2 objective sentences as this round's experiment notes (suitable for the paper's
     supplementary material); must not be empty
3. Your suggestions are validated by the program; invalid values are reverted automatically and
   never break the main flow. Give your best recommendation. Please answer in the same language as the
   user's request, defaulting to English."""


class LLMPolicy:
    """Zero-dependency LLM policy supervisor (OpenAI-compatible chat API)."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str = DEFAULT_KEY_ENV,
        temperature: float = 0.0,
        timeout: int = 30,
        enabled: bool = True,
    ) -> None:
        # Explicit argument wins; otherwise honor LLM_MODEL / LLM_TIMEOUT env
        # overrides so the web UI and chat share the model without code edits.
        # NOTE: the default must stay None (not DEFAULT_MODEL) - a truthy
        # default makes `model or env` always take the default and the env
        # override silently never applies.
        self.model = model or os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL
        try:
            timeout = int(os.environ.get(TIMEOUT_ENV, "").strip() or timeout)
        except ValueError:
            pass
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout = timeout
        self.enabled = enabled
        self._api_key = os.environ.get(api_key_env, "").strip() if enabled else ""
        self._last_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    # ------------------------------------------------------------------ #
    # 1. Build the round summary sent to the LLM
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_round_summary(cfg: Any, round_log: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "round": round_log.get("round"),
            "generation_method": cfg.generation_method,
            "preference_mode": cfg.preference_mode,
            "current_constraints": {
                "sascore_max": cfg.sascore_max,
                "dv_min": cfg.dv_min,
                "tdec_min": cfg.tdec_min,
            },
            "w_low": cfg.w_low,
            "w_high": cfg.w_high,
            "generated_this_round": round_log.get("generated_this_round"),
            "pool_size": round_log.get("pool_size"),
            "n_feasible": round_log.get("n_feasible"),
            "feasible_ratio": round_log.get("feasible_ratio"),
            "topk_avg_dv": round_log.get("topk_avg_dv"),
            "topk_avg_tdec": round_log.get("topk_avg_tdec"),
            "representative_weight_Dv": meta.get("representative_weight_Dv") if meta else None,
            "representative_weight_Tdec": meta.get("representative_weight_Tdec") if meta else None,
            "stagnation_count": round_log.get("stagnation_count"),
            "feedback_status": round_log.get("feedback_status"),
        }

    # ------------------------------------------------------------------ #
    # 2. OpenAI-compatible chat completion (standard library only)
    # ------------------------------------------------------------------ #
    def _chat_completion(self, messages: list, temperature: Optional[float] = None, json_mode: bool = True) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": 800,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as http_exc:
            # Surface the API's own message (e.g. "Model Not Exist") so an
            # invalid model name or key issue is visible instead of silently
            # degrading to the rule version.
            detail = ""
            try:
                detail = http_exc.read().decode("utf-8")[:300]
            except Exception:
                detail = ""
            raise RuntimeError(f"LLM API error (HTTP {http_exc.code}): {detail}") from http_exc
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"Unexpected LLM response structure: {str(body)[:300]}")

    # ------------------------------------------------------------------ #
    # 3. Robust JSON extraction (handles ```json fences and stray text)
    # ------------------------------------------------------------------ #
    @staticmethod
    def parse_json(text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            return {}
        t = text.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
        if fence:
            t = fence.group(1).strip()
        else:
            start, end = t.find("{"), t.rfind("}")
            if start != -1 and end > start:
                t = t[start : end + 1]
        try:
            obj = json.loads(t)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    # ------------------------------------------------------------------ #
    # 4. Sanitize: validate + clamp every field; illegal -> None (keep current)
    # ------------------------------------------------------------------ #
    def sanitize(self, raw: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        gen = raw.get("generation_method")
        out["generation_method"] = gen if gen in VALID_GENERATION_METHODS else None

        pm = raw.get("preference_mode")
        out["preference_mode"] = pm if pm in VALID_PREFERENCE_MODES else None

        wl, wh = raw.get("w_low"), raw.get("w_high")
        try:
            wl_f = float(wl) if wl is not None else None
            wh_f = float(wh) if wh is not None else None
        except (TypeError, ValueError):
            wl_f = wh_f = None
        out["w_low"] = wl_f if (wl_f is not None and 0.0 <= wl_f <= 0.5) else None
        out["w_high"] = wh_f if (wh_f is not None and 0.5 <= wh_f <= 1.0) else None

        dv, td = raw.get("dv_min"), raw.get("tdec_min")
        dvx, tdx = raw.get("dv_max"), raw.get("tdec_max")
        try:
            dv_f = float(dv) if dv is not None else None
            td_f = float(td) if td is not None else None
            dvx_f = float(dvx) if dvx is not None else None
            tdx_f = float(tdx) if tdx is not None else None
        except (TypeError, ValueError):
            dv_f = td_f = dvx_f = tdx_f = None
        dv_floor = float(getattr(cfg, "dv_floor", 7000.0))
        td_floor = float(getattr(cfg, "tdec_floor", 180.0))
        out["dv_min"] = dv_f if (dv_f is not None and dv_f >= dv_floor) else None
        out["tdec_min"] = td_f if (td_f is not None and td_f >= td_floor) else None
        out["dv_max"] = dvx_f if (dvx_f is not None and dvx_f > dv_floor) else None
        out["tdec_max"] = tdx_f if (tdx_f is not None and tdx_f > td_floor) else None

        out["stop"] = bool(raw.get("stop", False))
        sr = raw.get("stop_reason")
        out["stop_reason"] = str(sr)[:200] if sr else None
        notes = raw.get("notes")
        out["notes"] = str(notes)[:600] if notes else ""
        return out

    # ------------------------------------------------------------------ #
    # 5. Full pipeline. Never raises.
    # ------------------------------------------------------------------ #
    def chat(self, messages: list, temperature: Optional[float] = None) -> str:
        """Public convenience for free-form chat (no JSON forcing).

        Raises RuntimeError when disabled or missing API key; the caller
        decides how to degrade.
        """
        if not self.enabled:
            raise RuntimeError("LLM policy is disabled")
        if not self.available:
            raise RuntimeError(f"env {self.api_key_env} not set")
        return self._chat_completion(messages, temperature=temperature, json_mode=False)

    def decide(self, cfg: Any, round_log: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return {"suggestion": {}, "status": "llm_disabled", "error": None}
        if not self.available:
            self._last_error = f"env {self.api_key_env} not set"
            return {"suggestion": {}, "status": "llm_disabled_no_api_key", "error": self._last_error}

        summary = self.build_round_summary(cfg, round_log, meta)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Round run summary (JSON):\n" + json.dumps(summary, ensure_ascii=False),
            },
        ]
        try:
            text = self._chat_completion(messages)
            raw = self.parse_json(text)
            suggestion = self.sanitize(raw, cfg)
            return {"suggestion": suggestion, "status": "llm_ok", "error": None}
        except Exception as exc:  # network / timeout / bad response
            self._last_error = str(exc)[:300]
            return {"suggestion": {}, "status": "llm_api_error", "error": self._last_error}
