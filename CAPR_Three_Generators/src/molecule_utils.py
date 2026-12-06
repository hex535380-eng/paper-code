
from __future__ import annotations
import hashlib
from typing import Optional, Tuple

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED, Draw
    RDKIT_AVAILABLE = True
except Exception:
    Chem = None; Descriptors = None; QED = None; Draw = None; RDKIT_AVAILABLE = False

def canonicalize_smiles(smiles: str) -> Tuple[Optional[str], Optional[str]]:
    if not RDKIT_AVAILABLE:
        return None, 'RDKit is not available'
    try:
        if smiles is None:
            return None, 'empty SMILES'
        text = str(smiles).strip()
        if not text or text.lower() in {'nan', 'none', 'null'}:
            return None, 'empty SMILES'
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            return None, 'MolFromSmiles returned None'
        if mol.GetNumAtoms() == 0:
            return None, 'empty molecule'
        Chem.SanitizeMol(mol)
        can = Chem.MolToSmiles(mol, canonical=True)
        if not can:
            return None, 'empty canonical SMILES'
        return can, None
    except Exception as e:
        return None, str(e)

def is_valid_smiles(smiles: str) -> bool:
    can, err = canonicalize_smiles(smiles)
    return can is not None

def mol_from_smiles(smiles: str):
    if not RDKIT_AVAILABLE: return None
    try: return Chem.MolFromSmiles(smiles)
    except Exception: return None

def mol_image(smiles: str, path, size=(320,240)) -> bool:
    if not RDKIT_AVAILABLE: return False
    mol = mol_from_smiles(smiles)
    if mol is None: return False
    try:
        img = Draw.MolToImage(mol, size=size)
        img.save(path)
        return True
    except Exception:
        return False

def smiles_hash(smiles: str) -> str:
    return hashlib.md5(str(smiles).encode()).hexdigest()[:12]
