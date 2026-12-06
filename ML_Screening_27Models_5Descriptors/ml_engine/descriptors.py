from __future__ import annotations

from typing import Tuple, List
import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, rdMolDescriptors, MACCSkeys
except Exception:  # pragma: no cover
    Chem = None
    DataStructs = None
    Descriptors = None
    rdMolDescriptors = None
    MACCSkeys = None


def _require_rdkit():
    if Chem is None:
        raise ImportError("RDKit is required to compute molecular descriptors.")


def mol_from_smiles(smiles: str):
    _require_rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return mol


def _bitvect_to_array(bv, n_bits: int) -> np.ndarray:
    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def calc_rdkit2d(smiles_list: List[str]) -> pd.DataFrame:
    _require_rdkit()
    names = [name for name, _ in Descriptors.descList]
    fns = [fn for _, fn in Descriptors.descList]
    rows = []
    for smi in smiles_list:
        mol = mol_from_smiles(smi)
        vals = []
        for fn in fns:
            try:
                v = fn(mol)
                if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
                    vals.append(float(v))
                else:
                    vals.append(np.nan)
            except Exception:
                vals.append(np.nan)
        rows.append(vals)
    return pd.DataFrame(rows, columns=names)


def calc_maccs(smiles_list: List[str]) -> pd.DataFrame:
    _require_rdkit()
    rows = []
    for smi in smiles_list:
        mol = mol_from_smiles(smi)
        bv = MACCSkeys.GenMACCSKeys(mol)
        rows.append(_bitvect_to_array(bv, 167))
    return pd.DataFrame(rows, columns=[f"MACCS_{i}" for i in range(167)])


def calc_morgan(smiles_list: List[str], radius: int = 2, n_bits: int = 2048) -> pd.DataFrame:
    _require_rdkit()
    rows = []
    for smi in smiles_list:
        mol = mol_from_smiles(smi)
        bv = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        rows.append(_bitvect_to_array(bv, n_bits))
    return pd.DataFrame(rows, columns=[f"Morgan{n_bits}_{i}" for i in range(n_bits)])


def calc_atompair(smiles_list: List[str], n_bits: int = 2048) -> pd.DataFrame:
    _require_rdkit()
    rows = []
    for smi in smiles_list:
        mol = mol_from_smiles(smi)
        bv = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=n_bits)
        rows.append(_bitvect_to_array(bv, n_bits))
    return pd.DataFrame(rows, columns=[f"AtomPair{n_bits}_{i}" for i in range(n_bits)])


def calc_torsion(smiles_list: List[str], n_bits: int = 2048) -> pd.DataFrame:
    _require_rdkit()
    rows = []
    for smi in smiles_list:
        mol = mol_from_smiles(smi)
        bv = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=n_bits)
        rows.append(_bitvect_to_array(bv, n_bits))
    return pd.DataFrame(rows, columns=[f"TopologicalTorsion{n_bits}_{i}" for i in range(n_bits)])


def compute_descriptor_matrix(clean_df: pd.DataFrame, descriptor_name: str) -> Tuple[pd.DataFrame, List[str]]:
    smiles = clean_df["canonical_smiles"].astype(str).tolist()
    name = descriptor_name.lower()
    if name == "rdkit2d":
        X = calc_rdkit2d(smiles)
    elif name == "maccs":
        X = calc_maccs(smiles)
    elif name == "morgan2048":
        X = calc_morgan(smiles, radius=2, n_bits=2048)
    elif name == "atompair2048":
        X = calc_atompair(smiles, n_bits=2048)
    elif name == "topologicaltorsion2048":
        X = calc_torsion(smiles, n_bits=2048)
    else:
        raise ValueError(f"Unsupported descriptor: {descriptor_name}")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, list(X.columns)


DESCRIPTOR_LABELS = {
    "RDKit2D": "RDKit2D descriptors",
    "MACCS": "MACCS keys",
    "Morgan2048": "Morgan2048 fingerprints",
    "AtomPair2048": "AtomPair2048 fingerprints",
    "TopologicalTorsion2048": "TopologicalTorsion2048 fingerprints",
}
