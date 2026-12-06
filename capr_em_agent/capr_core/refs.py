# -*- coding: utf-8 -*-
"""refs.py - unified citation library built from a Google Scholar export CSV.

Turns google_scholar_energetic_materials_*.csv into a searchable reference
library so every literature citation in chat answers has one consistent,
well-formed format:

    [1] Klapötke, T. M., Stierstorfer, J., & Weber, B. (2009).
        New energetic materials: ... Inorganica Chimica Acta. doi:10.1016/j.ica.2008.10.014

API:
    lib = ReferenceLibrary()           # lazy-loads the CSV (auto-detect path)
    lib.count()                        # number of references
    hits = lib.find("copper 5-nitriminotetrazolates", k=5)
    ref  = lib.best_match("Some chunk of text mentioning a paper title")
    print(lib.citation(ref, index=1))
"""

from __future__ import annotations

import ast
import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF_DIR = PROJECT_ROOT / "literature"
DEFAULT_CSV = REF_DIR / "google_scholar_energetic_materials_2005_2018.csv"
_CSV_NAME_PATTERN = re.compile(r"google_scholar.*\.csv", flags=re.IGNORECASE)


@dataclass
class Ref:
    title: str
    doi: str = ""
    url: str = ""
    year: str = ""
    journal: str = ""
    topic: str = ""
    authors: List[str] = field(default_factory=list)
    gs_url: str = ""

    # ------------------------------------------------------------------ #
    def author_label(self, max_full: int = 3) -> str:
        """'Klapötke, T. M., Stierstorfer, J., & Weber, B.' or 'Klapötke et al.'"""
        names = [n.strip() for n in self.authors if n and n.strip()]
        if not names:
            return "Unknown"
        parsed = [_split_author(n) for n in names]
        if len(parsed) == 1:
            return _format_one(parsed[0])
        if len(parsed) <= max_full:
            return ", ".join(_format_one(p) for p in parsed[:-1]) + ", & " + _format_one(parsed[-1])
        return _format_one(parsed[0]) + " et al."

    def cite_text(self, with_doi: bool = True) -> str:
        """One-line unified citation without the [n] index."""
        year = f" ({self.year})" if self.year and self.year not in {"NA", "0", ""} else ""
        parts = [self.author_label() + year + ".", self.title.rstrip(".") + "."]
        if self.journal and self.journal not in {"NA", ""}:
            parts.append(self.journal.rstrip(".") + ".")
        if with_doi and self.doi and self.doi not in {"NA", ""}:
            parts.append(f"doi:{self.doi}")
        return " ".join(parts)


def _split_author(name: str) -> tuple:
    """'TM Klapötke' -> ('Klapötke', ['T', 'M']); 'Viswanath' -> ('Viswanath', []).
    Initials: 'TM' -> T, M (each capital); 'Q' -> Q; 'De' -> D."""
    tokens = re.split(r"\s+", name.strip())
    if len(tokens) <= 1:
        return tokens[0], []
    surname = tokens[-1]
    initials: List[str] = []
    for tok in tokens[:-1]:
        if not tok:
            continue
        if tok.isupper():
            initials.extend(ch for ch in tok if ch.isalpha())
        else:
            initials.append(tok[:1].upper())
    return surname, initials


def _format_one(pair: tuple) -> str:
    surname, initials = pair
    if initials:
        return f"{surname}, {'. '.join(initials)}."
    return surname


class ReferenceLibrary:
    def __init__(self, csv_path: Optional[Path] = None, verbose: bool = False) -> None:
        self.csv_path = Path(csv_path) if csv_path else DEFAULT_CSV
        self.verbose = verbose
        self._refs: List[Ref] = []
        self._vectorizer = None
        self._matrix = None
        self.load()

    # ------------------------------------------------------------------ #
    def load(self) -> None:
        if not self.csv_path.exists():
            # auto-discover google_scholar*.csv in literature/
            cands = sorted(REF_DIR.glob("google_scholar*.csv"))
            if not cands:
                if self.verbose:
                    print(f"[Refs] no Google Scholar CSV found under {REF_DIR}")
                return
            self.csv_path = cands[0]
        rows = []
        try:
            text = self.csv_path.read_text(encoding="utf-8-sig", errors="ignore")
        except Exception:
            text = self.csv_path.read_text(encoding="utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(text))
        header = next(reader, None)
        if header is None:
            return
        cols = {h.strip().lower(): i for i, h in enumerate(header)}
        for r in reader:
            if not r or not any(c.strip() for c in r):
                continue
            rows.append(self._row_to_ref(r, cols))
        self._refs = rows
        self._build_index()
        if self.verbose:
            print(f"[Refs] loaded {len(self._refs)} references from {self.csv_path.name}")

    @staticmethod
    def _row_to_ref(row: List[str], cols: dict) -> Ref:
        def g(key: str) -> str:
            i = cols.get(key)
            return row[i].strip() if i is not None and i < len(row) else ""

        title = g("title")
        authors_raw = g("authors")
        authors: List[str] = []
        if authors_raw:
            try:
                authors = [str(a).strip() for a in ast.literal_eval(authors_raw)]
            except Exception:
                authors = [a.strip("[]'\" ") for a in authors_raw.split(",") if a.strip()]
        return Ref(
            title=title,
            doi=g("doi"),
            url=g("article_url"),
            year=g("year"),
            journal=g("journal"),
            topic=g("topic"),
            authors=authors,
            gs_url=g("google_scholar_url"),
        )

    # ------------------------------------------------------------------ #
    def _build_index(self) -> None:
        if not self._refs:
            self._vectorizer = None
            self._matrix = None
            return
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = [f"{r.title} {r.journal} {r.topic} {' '.join(r.authors)}" for r in self._refs]
        # char n-grams: matches English titles from Chinese queries too
        # (e.g. "tetrazole high-energy-density material" still shares n-grams)
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(2, 3),
            max_features=100000,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(docs)

    def count(self) -> int:
        return len(self._refs)

    def _similarities(self, text: str):
        if self._vectorizer is None or self._matrix is None:
            return None
        from sklearn.metrics.pairwise import cosine_similarity

        q = self._vectorizer.transform([text])
        return cosine_similarity(q, self._matrix)[0]

    def find(self, query: str, k: int = 6, threshold: float = 0.20) -> List[Ref]:
        sims = self._similarities(query)
        if sims is None:
            return []
        order = sims.argsort()[::-1][: k * 2]
        out: List[Ref] = []
        for i in order:
            if float(sims[i]) < threshold:
                continue
            out.append(self._refs[int(i)])
            if len(out) >= k:
                break
        return out

    def best_match(self, text: str, threshold: float = 0.15) -> Optional[Ref]:
        """Match a literature chunk (e.g. a paragraph that starts with a title)
        to its citation record; None when no confident match. Requires both a
        high cosine similarity and at least one shared content word."""
        sims = self._similarities(text[:2000])
        if sims is None:
            return None
        i = int(sims.argmax())
        if float(sims[i]) < threshold:
            return None
        ref = self._refs[i]
        q_words = set(re.findall(r"[a-z]{4,}", text[:1000].lower()))
        t_words = set(re.findall(r"[a-z]{4,}", ref.title.lower()))
        # at least two shared content words -> guards against single generic
        # words like "quantum" or "paper" producing false matches
        if len(q_words & t_words) < 2:
            return None
        return ref

    def citation(self, ref: Ref, index: Optional[int] = None) -> str:
        prefix = f"[{index}] " if index is not None else ""
        return prefix + ref.cite_text()

    def render(self, refs: List[Ref], start_index: int = 1) -> str:
        lines = []
        for i, ref in enumerate(refs, start=start_index):
            lines.append(self.citation(ref, i))
        return "\n".join(lines)


if __name__ == "__main__":
    lib = ReferenceLibrary(verbose=True)
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "copper 5-nitriminotetrazolates"
    for r in lib.find(q, k=5):
        print(lib.citation(r))
