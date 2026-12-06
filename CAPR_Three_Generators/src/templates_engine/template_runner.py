
from __future__ import annotations
from pathlib import Path
import pandas as pd
from src.molecule_utils import RDKIT_AVAILABLE, Chem, canonicalize_smiles

if RDKIT_AVAILABLE:
    from rdkit.Chem import AllChem
else:
    AllChem = None

def load_templates(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {'template_id','template_family','smarts'}
    if not required.issubset(df.columns):
        raise ValueError(f'Template file must contain {required}')
    return df

def compile_reaction(smarts: str):
    if not RDKIT_AVAILABLE:
        return None, 'RDKit is not available'
    try:
        rxn = AllChem.ReactionFromSmarts(str(smarts))
        if rxn is None:
            return None, 'ReactionFromSmarts returned None'
        return rxn, None
    except Exception as e:
        return None, str(e)

def run_template_generation(seeds: pd.DataFrame, templates: pd.DataFrame, selected_ids=None,
                            max_products_per_seed=50, element_filter='CHNO', keep_invalid=True,
                            max_match_sites=10) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if selected_ids:
        selected = set(str(x) for x in selected_ids)
        templates = templates[templates['template_id'].astype(str).isin(selected)].copy()
    rows, failures = [], []
    if not RDKIT_AVAILABLE:
        raise RuntimeError('RDKit is required for SMARTS template generation. Install rdkit from conda-forge.')

    compiled = []
    for _, tr in templates.iterrows():
        rxn, err = compile_reaction(tr['smarts'])
        if err:
            failures.append({'seed_id':'__template__','parent_smiles':'','template_id':tr['template_id'],
                             'template_family':tr['template_family'],'failure_reason':err})
        else:
            compiled.append((tr, rxn))

    for _, seed in seeds.iterrows():
        parent = str(seed.get('SMILES','')).strip()
        parent_can, perr = canonicalize_smiles(parent)
        if parent_can is None:
            failures.append({'seed_id':seed.get('seed_id',''), 'parent_smiles':parent, 'template_id':'',
                             'template_family':'', 'failure_reason':f'Invalid seed: {perr}'})
            continue
        mol = Chem.MolFromSmiles(parent_can)
        n_this_seed = 0
        for tr, rxn in compiled:
            if n_this_seed >= max_products_per_seed:
                break
            try:
                reactants = list(rxn.GetReactants())
                if reactants:
                    n_matches = len(mol.GetSubstructMatches(reactants[0], uniquify=True))
                    if n_matches == 0:
                        continue
                    if n_matches > int(max_match_sites):
                        failures.append({'seed_id':seed.get('seed_id',''), 'parent_smiles':parent_can, 'template_id':tr['template_id'],
                                         'template_family':tr['template_family'], 'failure_reason':f'Skipped: {n_matches} possible match sites exceed max_match_sites={max_match_sites}'})
                        continue
                prods = rxn.RunReactants((mol,))
            except Exception as e:
                failures.append({'seed_id':seed.get('seed_id',''), 'parent_smiles':parent_can, 'template_id':tr['template_id'],
                                 'template_family':tr['template_family'], 'failure_reason':str(e)})
                continue
            if not prods:
                continue
            for prod_tuple in prods:
                if n_this_seed >= max_products_per_seed:
                    break
                for pmol in prod_tuple:
                    try:
                        Chem.SanitizeMol(pmol)
                        psmiles = Chem.MolToSmiles(pmol, canonical=True)
                        if element_filter and element_filter.upper() != 'ANY':
                            allowed = set(element_filter.upper())
                            atoms = {a.GetSymbol().upper() for a in pmol.GetAtoms()}
                            if not atoms.issubset(allowed):
                                raise ValueError('Element filter failed: ' + ','.join(sorted(atoms-allowed)))
                        can, err = canonicalize_smiles(psmiles)
                        if can:
                            rows.append({'parent_id': seed.get('seed_id',''), 'parent_smiles': parent_can,
                                         'template_id': tr['template_id'], 'template_family': tr['template_family'],
                                         'template_smarts': tr['smarts'], 'product_smiles': psmiles,
                                         'canonical_smiles': can, 'valid': True, 'failure_reason': ''})
                            n_this_seed += 1
                        elif keep_invalid:
                            rows.append({'parent_id': seed.get('seed_id',''), 'parent_smiles': parent_can,
                                         'template_id': tr['template_id'], 'template_family': tr['template_family'],
                                         'template_smarts': tr['smarts'], 'product_smiles': psmiles,
                                         'canonical_smiles': '', 'valid': False, 'failure_reason': err})
                    except Exception as e:
                        failures.append({'seed_id':seed.get('seed_id',''), 'parent_smiles':parent_can, 'template_id':tr['template_id'],
                                         'template_family':tr['template_family'], 'failure_reason':str(e)})

    products = pd.DataFrame(rows)
    if products.empty:
        products = pd.DataFrame(columns=['product_id','parent_id','parent_smiles','template_id','template_family','template_smarts','product_smiles','canonical_smiles','valid','unique','novel','failure_reason'])
    else:
        products = products.drop_duplicates(subset=['canonical_smiles','template_id','parent_id']).reset_index(drop=True)
        products['product_id'] = [f'P{i+1:06d}' for i in range(len(products))]
        products['unique'] = ~products.duplicated('canonical_smiles')
        products['novel'] = ~products['canonical_smiles'].isin(set(seeds['SMILES'].astype(str)))
        # reorder
        cols=['product_id','parent_id','parent_smiles','template_id','template_family','template_smarts','product_smiles','canonical_smiles','valid','unique','novel','failure_reason']
        products = products[cols]

    fail_df = pd.DataFrame(failures)
    if products.empty:
        stats = pd.DataFrame(columns=['template_id','template_family','n_matched_products','n_valid_products','n_unique_products'])
    else:
        stats = products.groupby(['template_id','template_family'], as_index=False).agg(
            n_matched_products=('product_id','size'), n_valid_products=('valid','sum'), n_unique_products=('unique','sum'))
    return products, stats, fail_df
