"""Molecule name registry for the autonomous agent.

Maps common energetic-material names and abbreviations to canonical SMILES.
Every entry is validated with RDKit at load time. The lookup uses boundary
matching so that short abbreviations do not match inside ordinary words.
"""
from __future__ import annotations

import re
from typing import Dict, Optional

from rdkit import Chem

MOLECULE_ALIASES: Dict[str, str] = {
    # TNT
    "tnt": "CC1=C(C=C(C=C1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    "trinitrotoluene": "CC1=C(C=C(C=C1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    # RDX
    "rdx": "C1N(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    "cyclotrimethylenetrinitramine": "C1N(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    # HMX
    "hmx": "C1N(CN(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    "octogen": "C1N(CN(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    "cyclotetramethylenetetranitramine": "C1N(CN(CN(CN1[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-])[N+](=O)[O-]",
    # PETN
    "petn": "C(CO[N+](=O)[O-])(CO[N+](=O)[O-])(CO[N+](=O)[O-])CO[N+](=O)[O-]",
    "pentaerythritol tetranitrate": "C(CO[N+](=O)[O-])(CO[N+](=O)[O-])(CO[N+](=O)[O-])CO[N+](=O)[O-]",
    # TATB
    "tatb": "Nc1c([N+](=O)[O-])c(N)c([N+](=O)[O-])c(N)c1[N+](=O)[O-]",
    "triaminotrinitrobenzene": "Nc1c([N+](=O)[O-])c(N)c([N+](=O)[O-])c(N)c1[N+](=O)[O-]",
    # NTO
    "nto": "O=C1C(=O)NNC1[N+](=O)[O-]",
    # DNAN
    "dnan": "COc1ccc(cc1[N+](=O)[O-])[N+](=O)[O-]",
    "dinitroanisole": "COc1ccc(cc1[N+](=O)[O-])[N+](=O)[O-]",
    # FOX-7
    "fox-7": "NC(=C(N)[N+](=O)[O-])[N+](=O)[O-]",
    "fox7": "NC(=C(N)[N+](=O)[O-])[N+](=O)[O-]",
    "diaminodinitroethylene": "NC(=C(N)[N+](=O)[O-])[N+](=O)[O-]",
    # Tetryl
    "tetryl": "CN(c1c([N+](=O)[O-])cc([N+](=O)[O-])c([N+](=O)[O-])c1)[N+](=O)[O-]",
    # HNS
    "hns": "O=[N+]([O-])c1cc(cc([N+](=O)[O-])c1[N+](=O)[O-])/C=C/c1cc(cc([N+](=O)[O-])c1[N+](=O)[O-])[N+](=O)[O-]",
    # DNT
    "dnt": "Cc1ccc(cc1[N+](=O)[O-])[N+](=O)[O-]",
    "dinitrotoluene": "Cc1ccc(cc1[N+](=O)[O-])[N+](=O)[O-]",
    # Nitroglycerin
    "ng": "C(C(CO[N+](=O)[O-])O[N+](=O)[O-])O[N+](=O)[O-]",
    "nitroglycerin": "C(C(CO[N+](=O)[O-])O[N+](=O)[O-])O[N+](=O)[O-]",
    # Nitromethane
    "nitromethane": "C[N+](=O)[O-]",
    # Picric acid
    "picric acid": "Oc1c([N+](=O)[O-])cc([N+](=O)[O-])c([N+](=O)[O-])c1",
    # Nitrobenzene
    "nitrobenzene": "O=[N+]([O-])c1ccccc1",
    # TNB
    "tnb": "[O-][N+](=O)c1cc(cc(c1)[N+](=O)[O-])[N+](=O)[O-]",
    "trinitrobenzene": "[O-][N+](=O)c1cc(cc(c1)[N+](=O)[O-])[N+](=O)[O-]",
    # Erythritol tetranitrate
    "erythritol tetranitrate": "C(C(CO[N+](=O)[O-])O[N+](=O)[O-])O[N+](=O)[O-]",
    # CL-20 / HNIW
    "cl-20": "O=[N+]([O-])N1C2N([N+](=O)[O-])CN3N([N+](=O)[O-])C(N1[N+](=O)[O-])N([N+](=O)[O-])C23",
    "cl20": "O=[N+]([O-])N1C2N([N+](=O)[O-])CN3N([N+](=O)[O-])C(N1[N+](=O)[O-])N([N+](=O)[O-])C23",
    "hniw": "O=[N+]([O-])N1C2N([N+](=O)[O-])CN3N([N+](=O)[O-])C(N1[N+](=O)[O-])N([N+](=O)[O-])C23",
    "hexanitrohexaazaisowurtzitane": "O=[N+]([O-])N1C2N([N+](=O)[O-])CN3N([N+](=O)[O-])C(N1[N+](=O)[O-])N([N+](=O)[O-])C23",
    # LLM-105
    "llm-105": "[O-][N+](=O)N1C(N)=C(N([N+](=O)[O-])N=C1N)[N+](=O)[O-]",
    "llm105": "[O-][N+](=O)N1C(N)=C(N([N+](=O)[O-])N=C1N)[N+](=O)[O-]",
    # TKX-50
    "tkx-50": "[NH3+]O.[NH3+]O.[O-]n1nnnc1-c1nnnn1[O-]",
    "tkx50": "[NH3+]O.[NH3+]O.[O-]n1nnnc1-c1nnnn1[O-]",
}


def validate_registry() -> None:
    """Raise if any registered SMILES cannot be parsed by RDKit."""
    for alias, smi in MOLECULE_ALIASES.items():
        if Chem.MolFromSmiles(smi) is None:
            raise RuntimeError(f"Invalid SMILES registered for '{alias}'")


def resolve_molecule_name(text: str) -> Optional[str]:
    """Return a canonical SMILES when the text names a known molecule."""
    q = text.lower()
    for alias, smi in MOLECULE_ALIASES.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", q):
            return smi
    return None


validate_registry()
