import random, json
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.error')
def seed_all(seed):
    random.seed(seed)
    try:
        import numpy as np; np.random.seed(seed)
        import torch; torch.manual_seed(seed)
    except ImportError: pass

def load_smiles(path):
    df=pd.read_csv(path)
    col=next((c for c in ['SMILES','smiles','canonical_smiles','Smiles'] if c in df),df.columns[0])
    return df[col].dropna().astype(str).tolist()
def canonical(s,chon=False):
    try:
        m=Chem.MolFromSmiles(str(s))
        if m is None or m.GetNumAtoms()<2: return None
        if chon and any(a.GetSymbol() not in ('C','H','O','N') for a in m.GetAtoms()): return None
        return Chem.MolToSmiles(m,isomericSmiles=True)
    except Exception: return None



def canonical_nostereo(s,chon=False):
    """Strict parse + canonical SMILES with stereochemistry stripped.

    The GuacaMol-pretrained character vocabulary contains no stereo or
    bond-direction tokens (@, slash, backslash); such markers in the domain
    corpus would be silently dropped by the encoder, corrupting those
    training strings. Removing stereo up front keeps every corpus character
    representable.
    """
    try:
        m=Chem.MolFromSmiles(str(s))
        if m is None or m.GetNumAtoms()<2: return None
        if chon and any(a.GetSymbol() not in ('C','H','O','N') for a in m.GetAtoms()): return None
        return Chem.MolToSmiles(m,isomericSmiles=False)
    except Exception: return None

def save_generated(smiles,origin,out,seed):
    rows=[]; seen=set()
    for i,s in enumerate(smiles):
        can=canonical(s)
        valid=can is not None
        unique=bool(valid and can not in seen)
        if valid: seen.add(can)
        rows.append(dict(generator=origin,seed=seed,sample_id=i+1,SMILES=str(s),canonical_smiles=can,valid=valid,unique=unique))
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=['generator','seed','sample_id','SMILES','canonical_smiles','valid','unique']).to_csv(out,index=False)
    return len(rows),sum(r['unique'] for r in rows)
