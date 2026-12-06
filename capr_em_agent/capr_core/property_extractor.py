# -*- coding: utf-8 -*-
"""Extract (molecule, property, value, unit) quadruples from literature chunks
so that literature values become structured, queryable data instead of buried
prose.

A heuristic, dependency-free regex extractor tuned for energetic materials. It
is deliberately conservative: a value is emitted only when it sits next to a
known property keyword and a plausible unit. Precision is preferred over
recall, because an incorrect number in a literature table is worse than a
missing one.

Outputs (written by the literature indexing command):
    outputs/literature_properties.json   list of rows
    outputs/literature_properties.csv    same, tabular

Each row: {"source", "molecule", "property", "value", "unit"}
"""

from __future__ import annotations

import re
from typing import List

# Property keyword -> canonical name.
PROPERTY_PATTERNS: List[tuple] = [
    (r"thermal decomposition temperature|decomposition temperature|\btdec\b|\bt_d\b", "Tdec"),
    (r"detonation velocity|\bdv\b|\bvod\b|velocity of detonation", "Dv"),
    (r"impact sensitivity|\bh50\b|h_50", "ImpactSensitivity"),
    (r"friction sensitivity", "FrictionSensitivity"),
    (r"density|\bcrystal density\b", "Density"),
    (r"oxygen balance|\bob\b", "OxygenBalance"),
    (r"enthalpy of formation|\bhof\b|\bdelta\s*hf\b", "HeatOfFormation"),
    (r"melting point|\btm\b", "MeltingPoint"),
    (r"boiling point|\btb\b", "BoilingPoint"),
    (r"sascore|\bsa\s*score\b", "SAScore"),
    (r"oxygen content", "OxygenContent"),
    (r"nitrogen content", "NitrogenContent"),
    (r"energy density", "EnergyDensity"),
    (r"heat of detonation|heat of explosion", "HeatOfDetonation"),
    (r"detonation pressure|\bpcj\b", "DetonationPressure"),
]

UNITS = (
    r"(?:km/s|m/s|ms|mm|cm|g/cm3|g cm-3|g\.cm-3|kg/m3|°c|c|k|°k|kj/mol|j/mol|kcal/mol|"
    r"g/mol|da|u|%|j/g|kj/kg|gpa|mpa|cm3|mol|μm|um)"
)
_NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
_VALUE = r"(?:\d+(?:\.\d+)?(?:\s*(?:[-–~]|to)\s*\d+(?:\.\d+)?)?)"
_MOD = r"(?:[a-zA-Z]+\s*)?"  # optional connective words before the number
_NAME = (
    r"(?:TATB|RDX|HMX|PETN|TNT|NTO|DNAN|FOX-7|Tetryl|HNS|DNT|LLM-105|TKX-50|DAAF|DAAzF|"
    r"CL-20|HNIW|NQ|TNB|TNP|nitroglycerin|nitromethane|picric acid|nitrobenzene|"
    r"1,3,5-trinitrobenzene|2,4,6-trinitrotoluene|cyclotrimethylene|cyclotetramethylene|"
    r"hexanitrohexaazaisowurtzitane|triaminotrinitrobenzene)"
)
_NAME_RE = re.compile(_NAME, flags=re.IGNORECASE)


def extract_from_chunks(chunks: List[str], sources: List[str]) -> List[dict]:
    rows: List[dict] = []
    for text, src in zip(chunks, sources):
        rows.extend(_extract_chunk(text, src))
    return rows


def _extract_chunk(text: str, source: str) -> List[dict]:
    out: List[dict] = []
    t = re.sub(r"\s+", " ", (text or ""))
    for prop_re, prop_name in PROPERTY_PATTERNS:
        # Pattern A: (molecule)? <property> [of molecule]? <modifiers> <value> <unit>
        for m in re.finditer(
            rf"((?:{_NAME})\s+)?(?:{prop_re})(?:\s+of\s+{_NAME})?"
            rf"\s*[=:~≈]?\s*{_MOD}({_VALUE})\s*({UNITS})",
            t,
            flags=re.IGNORECASE,
        ):
            mol = m.group(1)
            if not mol:
                # Nearest molecule name within the preceding 60 characters, rather
                # than the chunk's first name, which may belong to another compound.
                before = t[max(0, m.start() - 60) : m.start()]
                names_before = _NAME_RE.findall(before)
                mol = names_before[-1] if names_before else ""
            out.append(_row(source, (mol or "").strip(), prop_name, m.group(2), m.group(3)))
    return out


def _row(source, molecule, prop, value, unit) -> dict:
    return {
        "source": source,
        "molecule": (molecule or "").strip(),
        "property": prop,
        "value": value,
        "unit": (unit or "").lower(),
    }
