
from __future__ import annotations
from pathlib import Path
import json, re, zipfile, shutil
import pandas as pd

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def slug(s: str) -> str:
    s = str(s or 'run').strip().lower()
    s = re.sub(r'[^a-z0-9_\-]+', '_', s)
    return re.sub(r'_+', '_', s).strip('_') or 'run'

def read_smiles_file(path: str | Path, smiles_col: str | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in ['.csv']:
        df = pd.read_csv(path)
        if smiles_col and smiles_col in df.columns:
            df['SMILES'] = df[smiles_col].astype(str)
        elif 'SMILES' not in df.columns:
            # choose first text-like column
            df['SMILES'] = df.iloc[:, 0].astype(str)
    else:
        rows = []
        for i, line in enumerate(path.read_text(encoding='utf-8', errors='ignore').splitlines(), start=1):
            line = line.strip()
            if not line or line.lower() == 'smiles':
                continue
            rows.append({'seed_id': f'U{i:04d}', 'SMILES': line.split()[0]})
        df = pd.DataFrame(rows)
    if 'seed_id' not in df.columns:
        df.insert(0, 'seed_id', [f'S{i+1:04d}' for i in range(len(df))])
    return df

def write_json(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def make_zip(folder: str | Path, zip_name: str = 'results.zip') -> Path:
    folder = Path(folder)
    zip_path = folder / zip_name
    tmp = folder / ('.' + zip_name + '.tmp')
    if zip_path.exists(): zip_path.unlink()
    if tmp.exists(): tmp.unlink()
    store_ext = {'.png','.pdf','.svg','.tiff','.tif','.jpg','.jpeg','.pt','.pth'}
    with zipfile.ZipFile(tmp, 'w') as zf:
        for p in sorted(folder.rglob('*')):
            if not p.is_file():
                continue
            if p.name == zip_path.name or p.name == tmp.name or p.suffix.lower()=='.zip':
                continue
            arc = str(p.relative_to(folder)).replace('\\','/')
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in store_ext else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=arc, compress_type=ctype)
    tmp.replace(zip_path)
    return zip_path
