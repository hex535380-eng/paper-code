# -*- coding: utf-8 -*-
"""sanity_check.py - benchmark the local ML predictors against literature
values for well-known energetic molecules.

Run standalone:
    python sanity_check.py                # print table, save outputs/sanity_report.csv
Or from the chat agent: "sanity check / how accurate is the prediction".

Literature values below are commonly reported reference values (rounded);
they are meant as sanity anchors, NOT as an authoritative database. For the
paper, cross-check against the sources you ingest into literature/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from capr_core.ml_predictor import MLPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# name -> SMILES (RDKit-validated, same as chat_agent map)
BENCHMARKS = [
    {
        "name": "TNT",
        "smiles": "CC1=C(C=C(C=C1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
        "dv_ref": 6930.0,
        "tdec_ref": 295.0,
    },
    {
        "name": "RDX",
        "smiles": "C1N(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
        "dv_ref": 8750.0,
        "tdec_ref": 210.0,
    },
    {
        "name": "HMX",
        "smiles": "C1N(CN(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
        "dv_ref": 9100.0,
        "tdec_ref": 280.0,
    },
    {
        "name": "PETN",
        "smiles": "C(CO[N+](=O)[O-])(CO[N+](=O)[O-])(CO[N+](=O)[O-])CO[N+](=O)[O-]",
        "dv_ref": 8400.0,
        "tdec_ref": 165.0,
    },
    {
        "name": "TATB",
        "smiles": "Nc1c([N+](=O)[O-])c(N)c([N+](=O)[O-])c(N)c1[N+](=O)[O-]",
        "dv_ref": 7760.0,
        "tdec_ref": 350.0,
    },
    {
        "name": "NTO",
        "smiles": "O=C1C(=O)NNC1[N+](=O)[O-]",
        "dv_ref": 8500.0,
        "tdec_ref": 270.0,
    },
    {
        "name": "DNAN",
        "smiles": "COc1ccc(cc1[N+](=O)[O-])[N+](=O)[O-]",
        "dv_ref": 6000.0,
        "tdec_ref": 290.0,
    },
    {
        "name": "FOX-7",
        "smiles": "NC(=C(N)[N+](=O)[O-])[N+](=O)[O-]",
        "dv_ref": 8870.0,
        "tdec_ref": 240.0,
    },
    {
        "name": "Nitromethane",
        "smiles": "C[N+](=O)[O-]",
        "dv_ref": 6400.0,
        "tdec_ref": None,
    },
    {
        "name": "Picric acid",
        "smiles": "Oc1c([N+](=O)[O-])cc([N+](=O)[O-])c([N+](=O)[O-])c1",
        "dv_ref": 7350.0,
        "tdec_ref": None,
    },
]


@dataclass
class SanityRow:
    name: str
    smiles: str
    dv_pred: float
    dv_ref: float
    dv_err_pct: float
    tdec_pred: float
    tdec_ref: Optional[float]
    tdec_err_pct: Optional[float]
    feasible: bool


def run_sanity(verbose: bool = True) -> List[SanityRow]:
    pred = MLPredictor(strict_schema=False).predict([b["smiles"] for b in BENCHMARKS])
    rows: List[SanityRow] = []
    for b, (_, row) in zip(BENCHMARKS, pred.iterrows()):
        dv = float(row["Dv"])
        td = float(row["Tdec"])
        dv_ref = float(b["dv_ref"])
        td_ref = b["tdec_ref"]
        dv_err = (dv - dv_ref) / dv_ref * 100.0
        td_err = ((td - td_ref) / td_ref * 100.0) if td_ref else None
        feasible = dv >= 8500.0 and td >= 200.0 and float(row["SAScore"]) <= 7.0
        rows.append(
            SanityRow(
                name=b["name"],
                smiles=b["smiles"],
                dv_pred=dv,
                dv_ref=dv_ref,
                dv_err_pct=dv_err,
                tdec_pred=td,
                tdec_ref=td_ref,
                tdec_err_pct=td_err,
                feasible=feasible,
            )
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "name": r.name,
                "smiles": r.smiles,
                "Dv_pred_m_s": round(r.dv_pred, 1),
                "Dv_ref_m_s": r.dv_ref,
                "Dv_err_pct": round(r.dv_err_pct, 1),
                "Tdec_pred_C": round(r.tdec_pred, 1),
                "Tdec_ref_C": r.tdec_ref if r.tdec_ref is not None else "",
                "Tdec_err_pct": round(r.tdec_err_pct, 1) if r.tdec_err_pct is not None else "",
                "feasible_default": r.feasible,
            }
            for r in rows
        ]
    )
    csv_path = OUTPUT_DIR / "sanity_report.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    if verbose:
        print(f"Sanity check vs literature values ({len(rows)} molecules)")
        print(df.to_string(index=False))
        dv_mae = sum(abs(r.dv_err_pct) for r in rows) / len(rows)
        print(f"\nMean |Dv error|: {dv_mae:.1f}%")
    return rows


def sanity_text() -> str:
    rows = run_sanity(verbose=False)
    lines = ["[Sanity check] local models vs literature reference values (anchors, verify with your sources):"]
    for r in rows:
        td = f"Tdec {r.tdec_pred:.0f}C (ref {r.tdec_ref:.0f}) {r.tdec_err_pct:+.0f}%" if r.tdec_ref else f"Tdec {r.tdec_pred:.0f}C"
        lines.append(
            f"  {r.name:<14} Dv {r.dv_pred:.0f} (ref {r.dv_ref:.0f}) {r.dv_err_pct:+.1f}%  | {td}"
        )
    mae = sum(abs(r.dv_err_pct) for r in rows) / len(rows)
    lines.append(f"\nMean |Dv deviation|: {mae:.1f}% (differences vs literature are expected; watch trend consistency)")
    lines.append("Full report: outputs/sanity_report.csv")
    return "\n".join(lines)


if __name__ == "__main__":
    run_sanity(verbose=True)
