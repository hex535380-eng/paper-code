# -*- coding: utf-8 -*-
"""
Reaction-template-based energetic molecule generator for the agent.

This is a simplified but fully functional version of your original script:
- Loads seed SMILES from a CSV (column name: "SMILES")
- Applies a library of RDKit reaction SMARTS templates over multiple generations
- Excludes any molecules that are already in the seed set
- Returns a list of canonical SMILES for new molecules

It is designed to be lightweight enough for web use while keeping the
reaction-template design logic.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Any, Optional, Set

import random
import warnings

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

try:
    from tqdm import tqdm
except Exception:
    # If tqdm is not available we just use a no-op replacement
    def tqdm(iterable, **kwargs):
        return iterable

warnings.filterwarnings("ignore")

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class TemplateGeneratorConfig:
    seed_csv: Path
    num_generations: int = 3
    mw_upper: float = 600.0


class TemplateGenerator:
    """Minimal reaction-template generator used inside the Agent."""

    # A slightly reduced subset of your templates (to keep runtime reasonable).
    REACTION_TEMPLATES = [
        # Aromatic nitration
        "[cH:1]>>[cN+:1](=O)[O-]",
        "[cH:1][cH:2]>>[cN+:1](=O)[O-][cH:2]",
        "[cH:1]c>>[cN+:1](=O)[O-]c",
        # Hydroxyl nitration (robust subset)
        "[OH:1]>>[ONO2:1]",
        "[OH:1]C>>[ONO2:1]C",
        # Amine nitration
        "[NH2:1]>>[NN+:1](=O)[O-]",
        "C[NH2:1]>>C[NN+:1](=O)[O-]",
        # Halogen to nitro
        "[Cl:1]>>[N+:1](=O)[O-]",
        "C[Cl:1]>>C[N+:1](=O)[O-]",
        "[Br:1]>>[N+:1](=O)[O-]",
        # Nitrate ester from alcohol
        "c1ccccc1O>>c1ccccc1ONO2",
        "CCO>>CCONO2",
        # Simple azidation
        "[Cl:1]>>[N-:1]-[N+]#N",
        "[Br:1]>>[N-:1]-[N+]#N",
        "[NH2:1]>>[N-:1]-[N+]#N",
    ]

    def __init__(
        self,
        seed_csv: Optional[Path] = None,
        num_generations: int = 3,
        mw_upper: float = 600.0,
        random_seed: Optional[int] = None,
    ) -> None:
        if seed_csv is None:
            seed_csv = DATA_DIR / "M-SMILES-chushi.csv"
        self.cfg = TemplateGeneratorConfig(
            seed_csv=seed_csv,
            num_generations=num_generations,
            mw_upper=mw_upper,
        )
        # None -> non-deterministic (different molecules every run); an int
        # reproduces a specific run (useful for experiments / papers).
        self._rng = random.Random(random_seed)
        self.seed_smiles: Set[str] = set()
        self.all_smiles: Set[str] = set()
        self.compiled_reactions = self._compile_reactions()

    # ---------------- core helpers ----------------

    def _compile_reactions(self):
        compiled = []
        for smarts in self.REACTION_TEMPLATES:
            try:
                rxn = AllChem.ReactionFromSmarts(smarts)
                if rxn is not None:
                    compiled.append(rxn)
            except Exception:
                # If any template cannot be compiled we just skip it
                continue
        return compiled

    def _canonical(self, smi: str) -> Optional[str]:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return Chem.MolToSmiles(m)

    def _load_seeds(self) -> List[str]:
        if not self.cfg.seed_csv.exists():
            raise FileNotFoundError(
                f"Seed CSV not found: {self.cfg.seed_csv}. "
                "Please provide M-SMILES-chushi.csv under data/ with a 'SMILES' column."
            )
        df = pd.read_csv(self.cfg.seed_csv)
        if "SMILES" not in df.columns:
            raise ValueError("Seed CSV must contain a 'SMILES' column.")
        seeds = []
        for s in df["SMILES"]:
            cano = self._canonical(str(s))
            if cano:
                seeds.append(cano)
        seeds = sorted(set(seeds))
        self.seed_smiles = set(seeds)
        self.all_smiles = set(seeds)
        print(f"[TemplateGenerator] Loaded {len(seeds)} unique seed molecules.")
        return seeds

    def _apply_all_reactions(self, smi: str, reactions: Optional[List[Any]] = None) -> List[str]:
        """Apply reaction templates to one SMILES (defaults to all compiled)."""
        out: List[str] = []
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return out
        for rxn in (reactions if reactions is not None else self.compiled_reactions):
            try:
                prods = rxn.RunReactants((mol,))
            except Exception:
                continue
            if not prods:
                continue
            for prod_tuple in prods:
                try:
                    prod = prod_tuple[0]
                    Chem.SanitizeMol(prod)
                    new_smi = Chem.MolToSmiles(prod)
                    cano = self._canonical(new_smi)
                    if not cano:
                        continue
                    # MW upper bound
                    m2 = Chem.MolFromSmiles(cano)
                    if m2 is None:
                        continue
                    if Descriptors.MolWt(m2) >= self.cfg.mw_upper:
                        continue
                    # skip seeds
                    if cano in self.seed_smiles:
                        continue
                    out.append(cano)
                except Exception:
                    continue
        return out

    # ---------------- public API ----------------

    def generate_candidates(self) -> List[str]:
        """Run multi-generation reaction-template expansion and return new SMILES.

        With random_seed=None (the default) each call explores a different
        random subset of seeds and reactions, so consecutive runs produce
        different molecules instead of an identical list.
        """
        seeds = self._load_seeds()
        if not seeds:
            raise RuntimeError("No valid seed molecules were found (seed list is empty).")

        # Non-deterministic mode: shuffle so each run reacts a different subset.
        if self._rng is not None:
            self._rng.shuffle(seeds)

        current_pool: Set[str] = set(seeds)
        new_all: Set[str] = set()

        for gen in range(self.cfg.num_generations):
            print(f"[TemplateGenerator] Generation {gen + 1}/{self.cfg.num_generations}")
            # Sample a random subset of the pool and of the reaction templates
            # per generation (keeps runtime bounded, adds diversity).
            pool_items = list(current_pool)
            if self._rng is not None:
                self._rng.shuffle(pool_items)
                n_pool = max(1, int(len(pool_items) * 0.5))
                pool_items = pool_items[:n_pool]
                reactions = self.compiled_reactions[:]
                self._rng.shuffle(reactions)
                reactions = reactions[: max(1, int(len(reactions) * 0.7))]
            else:
                reactions = self.compiled_reactions
            next_new: Set[str] = set()
            for smi in tqdm(pool_items):
                for prod in self._apply_all_reactions(smi, reactions):
                    if (prod not in self.seed_smiles) and (prod not in self.all_smiles):
                        next_new.add(prod)
                        self.all_smiles.add(prod)
            print(f"  New molecules in this generation: {len(next_new)}")
            new_all.update(next_new)
            # Next generation reacts on the union of everything seen so far
            current_pool = current_pool.union(next_new)
            if not next_new:
                print("  No new molecules generated; stopping early.")
                break

        final_list = sorted(new_all)
        print(f"[TemplateGenerator] Total new molecules (deduplicated): {len(final_list)}")
        return final_list


def main():
    gen = TemplateGenerator()
    gen.generate_candidates()


if __name__ == "__main__":
    main()
