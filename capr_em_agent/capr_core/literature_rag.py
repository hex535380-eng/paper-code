# -*- coding: utf-8 -*-
"""literature_rag.py - top-journal-grade RAG over the literature/ folder.

v24 pipeline (every tier is optional and degrades gracefully):

  P0 parsing   : PyMuPDF layout-aware extraction (two-column reflow, header /
                 footer removal, references-section exclusion), paragraph-level
                 structural chunking that keeps the page number in the source
                 label, explicit note when a PDF looks scanned (no text layer).
  P1 retrieval : Hybrid retrieval = BM25 (self-implemented, zero deps) +
                 TF-IDF char n-gram (sklearn) + dense embeddings (fastembed
                 ONNX zh+en small models, no torch) -> Reciprocal Rank Fusion
                 -> optional cross-encoder rerank (fastembed TextReranker).
                 LLM query expansion when a key is available.
  P2 research  : property (molecule, property, value, unit) extraction into
                 outputs/literature_properties.json / .csv (see
                 agent/property_extractor.py), claim-level sources with page
                 numbers, reproducible build log outputs/literature_build.log.

API (unchanged from v12..v23 so the chat agent keeps working):
    idx = LiteratureIndex()                     # lazy build/reload
    idx.search("TATB decomposition temperature", k=5)  # -> [Hit(text, source, score)]
    python -m agent.literature_rag --rebuild    # force rebuild + diagnostics
    python -m agent.rag_eval                    # golden-set evaluation
"""

from __future__ import annotations

import json
import os
import pickle
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LITERATURE_DIR = PROJECT_ROOT / "literature"
OUTPUTS = PROJECT_ROOT / "outputs"
INDEX_PATH = OUTPUTS / "literature_index.pkl"
BUILD_LOG = OUTPUTS / "literature_build.log"
PROPERTIES_JSON = OUTPUTS / "literature_properties.json"
PROPERTIES_CSV = OUTPUTS / "literature_properties.csv"

_TEXT_EXT = {".txt", ".md", ".markdown", ".rst"}
_PDF_EXT = {".pdf"}
_CHUNK_MAX = 900  # characters per chunk
_REF_HEADINGS = re.compile(
    r"^\s*(references|bibliography|literature cited|references\s*\[?\d?)\]?\s*:?\s*$",
    flags=re.IGNORECASE,
)


@dataclass
class Hit:
    text: str
    source: str  # e.g. "literature/2024_review.md" or "literature/xxx.pdf [p.3]"
    score: float  # normalized fusion score, 0..1 (1 = best hit)


# --------------------------------------------------------------------------- #
# P0: parsing helpers
# --------------------------------------------------------------------------- #
def _page_body_blocks(page) -> List[tuple]:
    """Extract body text blocks from one PDF page with layout awareness:
    drop header/footer strips, reflow two-column pages into reading order.

    Returns [(x0, y0, text), ...] in reading order.
    """
    try:
        rect = page.rect
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text blocks
    except Exception:
        return []
    w, h = rect.width, rect.height
    body = []
    for b in blocks:
        x0, y0, _, y1, text = b[0], b[1], b[2], b[3], b[4]
        t = (text or "").strip()
        if not t:
            continue
        # Header / footer strip heuristic: short text at the very top/bottom.
        if (y0 < 0.06 * h or y1 > 0.94 * h) and len(t) < 120:
            continue
        body.append((x0, y0, t))
    if not body:
        return []
    # Two-column detection: split blocks around the page midpoint.
    left = [b for b in body if b[0] < 0.5 * w]
    right = [b for b in body if b[0] >= 0.5 * w]
    if len(left) >= 2 and len(right) >= 2:
        left.sort(key=lambda b: (b[1], b[0]))
        right.sort(key=lambda b: (b[1], b[0]))
        return left + right
    body.sort(key=lambda b: (b[1], b[0]))
    return body


def _parse_pdf(path: Path) -> List[tuple]:
    """Return [(text, page_no)] for a PDF. PyMuPDF first (layout-aware);
    falls back to pypdf if PyMuPDF is missing."""
    try:
        import fitz  # PyMuPDF
    except Exception:
        fitz = None
    if fitz is not None:
        try:
            # MuPDF prints noisy 'syntax error ...' diagnostics to stderr for
            # damaged/non-standard content streams; silence them here.
            import contextlib
            import io

            with contextlib.redirect_stderr(io.StringIO()):
                doc = fitz.open(str(path))
                out = []
                for pno, page in enumerate(doc, 1):
                    blocks = _page_body_blocks(page)
                    if blocks:
                        out.append(("\n".join(b[2] for b in blocks), pno))
                doc.close()
            return out
        except Exception:
            pass
    # Fallback: pypdf text layer, page by page.
    try:
        from pypdf import PdfReader
    except Exception:
        return []
    try:
        reader = PdfReader(str(path))
        return [
            ("\n\n".join((page.extract_text() or "") for page in reader.pages[:1]), 1)
            if False
            else (p.extract_text() or "", i + 1)
            for i, p in enumerate(reader.pages)
        ]
    except Exception:
        return []


def _split_references(text: str) -> tuple:
    """Split (body, references): everything after a References heading is kept
    out of the searchable body but counted for diagnostics."""
    lines = text.splitlines()
    idx = None
    for i, ln in enumerate(lines):
        if _REF_HEADINGS.match(ln.strip()):
            idx = i
            break
    if idx is None:
        return text, ""
    return "\n".join(lines[:idx]), "\n".join(lines[idx:])


def _chunk_text(text: str, source: str, max_len: int = _CHUNK_MAX) -> List[tuple]:
    """Paragraph-aware chunking with hard cuts; every chunk keeps the source."""
    chunks: List[tuple] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for p in paragraphs:
        p = re.sub(r"\s+", " ", p)
        if len(p) <= max_len:
            chunks.append((p, source))
            continue
        for i in range(0, len(p), max_len):
            chunks.append((p[i : i + max_len], source))
    return chunks


# --------------------------------------------------------------------------- #
# P1: BM25 (self-implemented, zero dependencies)
# --------------------------------------------------------------------------- #
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fa5]")
_EN_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    """English lowercase words + Chinese unigram/bigram sliding window.
    No external tokenizer needed; works for mixed zh/en chemistry text."""
    t = (text or "").lower()
    toks = _EN_WORD_RE.findall(t)
    zh = _ZH_CHAR_RE.findall(t)
    toks.extend(zh)
    for i in range(len(zh) - 1):
        toks.append(zh[i] + zh[i + 1])
    return toks


class BM25Index:
    """Okapi BM25 with k1=1.5, b=0.75 over sparse postings."""

    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.texts = texts
        self.k1 = k1
        self.b = b
        self._tokens = [_tokenize(t) for t in texts]
        self._doc_len = np_len = [len(t) for t in self._tokens]
        self._avgdl = (sum(np_len) / len(np_len)) if np_len else 1.0
        df: dict = {}
        self._postings: dict = {}  # token -> {doc_idx: tf}
        for di, toks in enumerate(self._tokens):
            freq = Counter(toks)
            for tok, tf in freq.items():
                self._postings.setdefault(tok, {})[di] = tf
                df[tok] = df.get(tok, 0) + 1
        n_docs = len(texts)
        self._idf = {
            tok: float(1.0 + ((n_docs - d + 0.5) / (d + 0.5)))
            for tok, d in df.items()
        }
        self._n = n_docs

    def score(self, query: str, top_k: int = 200) -> List[int]:
        if not self._n:
            return []
        q_tokens = set(_tokenize(query))
        scores: dict = {}
        for tok in q_tokens:
            post = self._postings.get(tok)
            if not post:
                continue
            idf = self._idf[tok]
            for di, tf in post.items():
                dl = self._doc_len[di]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                scores[di] = scores.get(di, 0.0) + idf * (tf * (self.k1 + 1)) / denom
        if not scores:
            return []
        order = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return order


# --------------------------------------------------------------------------- #
# Main index
# --------------------------------------------------------------------------- #
class LiteratureIndex:
    def __init__(self, rebuild: bool = False, verbose: bool = False) -> None:
        self.verbose = verbose
        self._chunks: List[str] = []
        self._sources: List[str] = []
        self._vectorizer = None
        self._matrix = None
        self._bm25: Optional[BM25Index] = None
        self._dense = None  # optional fastembed matrix
        self._rerank = None
        self._dense_ok = False
        self._rerank_ok = False
        self._manifest: dict = {}
        self._refs_excluded = 0
        self._build_info: dict = {}
        if rebuild:
            self.build()
        elif INDEX_PATH.exists():
            try:
                self._load()
                if self._manifest != self._current_manifest():
                    print("[LiteratureIndex] Source files changed. The saved index is stale; "
                          "run 'python scripts/initialize.py --component literature --force' explicitly. "
                          "No automatic re-indexing will occur.")
            except Exception as exc:
                raise RuntimeError(
                    "Saved literature index could not be read. Explicitly rebuild with "
                    "python scripts/initialize.py --component literature --force"
                ) from exc
        else:
            # Do not process a large PDF collection during a chat request.
            # First-time indexing is an EXPLICIT one-time setup step.
            self._build_info = {"status": "NOT_INITIALIZED", "files": 0, "chunks": 0}
            print("[LiteratureIndex] Not initialized. Put documents into literature/ "
                  "then run python scripts/initialize.py --component literature")

    # ---- manifest / rebuild detection (unchanged semantics) ---------------- #
    def _current_manifest(self) -> dict:
        if not LITERATURE_DIR.exists():
            return {}
        out = {}
        for p in LITERATURE_DIR.rglob("*"):
            if not p.is_file():
                continue
            if p.name.upper().startswith("README") or re.search(
                r"google_scholar.*\.csv$", p.name, flags=re.IGNORECASE
            ):
                continue
            if p.suffix.lower() not in (_TEXT_EXT | _PDF_EXT):
                continue
            try:
                out[str(p.relative_to(PROJECT_ROOT))] = p.stat().st_mtime
            except Exception:
                pass
        return out

    def _needs_rebuild(self) -> bool:
        if not INDEX_PATH.exists():
            return True
        try:
            with open(INDEX_PATH, "rb") as f:
                data = pickle.load(f)
            return data.get("manifest") != self._current_manifest()
        except Exception:
            return True

    # ---- diagnostics -------------------------------------------------------- #
    def scan_summary(self) -> str:
        lines = []
        if not LITERATURE_DIR.exists():
            return (
                f"literature/ folder not found at {LITERATURE_DIR}.\n"
                "Create it and put your papers there (txt/md/pdf)."
            )
        files = [p for p in LITERATURE_DIR.rglob("*") if p.is_file()]
        if not files:
            return f"literature/ folder exists at {LITERATURE_DIR} but is EMPTY."
        by_ext: dict = {}
        for p in files:
            by_ext[p.suffix.lower()] = by_ext.get(p.suffix.lower(), 0) + 1
        lines.append(f"literature/ contains {len(files)} file(s):")
        for ext, cnt in sorted(by_ext.items()):
            lines.append(f"  {ext or '(no extension)'}: {cnt}")
        n_pdf = by_ext.get(".pdf", 0)
        if n_pdf:
            from importlib.util import find_spec

            if find_spec("fitz") is not None:
                pdf_note = f"PyMuPDF layout-aware reader active, reading {n_pdf} PDF(s)."
            elif find_spec("pypdf") is not None:
                pdf_note = f"PyMuPDF missing (fallback pypdf text layer), reading {n_pdf} PDF(s)."
            else:
                pdf_note = (
                    f"no PDF reader installed -> {n_pdf} PDF(s) skipped. "
                    "Install: pip install pymupdf  (or save papers as .txt/.md)"
                    )
            lines.append("  " + pdf_note)
            lines.append(
                "  (scanned PDFs without a text layer need OCR first: "
                "pip install ocrmypdf && ocrmypdf in.pdf out.pdf)"
            )
        unsupported = [p for p in files if p.suffix.lower() not in _TEXT_EXT | _PDF_EXT]
        if unsupported:
            exts = sorted({p.suffix.lower() or "(none)" for p in unsupported})
            lines.append(
                f"  unsupported formats (ignored): {', '.join(exts)} - only .txt/.md/.pdf are read"
            )
        # retrieval backends
        lines.append("  retrieval: " + " + ".join(self._active_backends()))
        return "\n".join(lines)

    def _active_backends(self) -> List[str]:
        b = ["BM25", "TF-IDF"]
        if self._dense_ok:
            b.append("dense(fastembed zh+en)")
        if self._rerank_ok:
            b.append("rerank(cross-encoder)")
        return b

    # ---- collection --------------------------------------------------------- #
    def _collect(self) -> List[tuple]:
        if not LITERATURE_DIR.exists():
            return []
        out: List[tuple] = []
        n_refs_excluded = 0
        for p in sorted(LITERATURE_DIR.rglob("*")):
            if not p.is_file():
                continue
            if p.name.upper().startswith("README"):
                continue
            if re.search(r"google_scholar.*\.csv$", p.name, flags=re.IGNORECASE):
                continue
            suffix = p.suffix.lower()
            if suffix in _TEXT_EXT:
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                items = [(text, 1)]
            elif suffix in _PDF_EXT:
                items = _parse_pdf(p)
                if not items:
                    continue
            else:
                continue
            label = str(p.relative_to(PROJECT_ROOT))
            for page_text, pno in items:
                page_text = (page_text or "").strip()
                if not page_text:
                    continue
                body, refs = _split_references(page_text)
                if refs.strip():
                    n_refs_excluded += 1
                src = f"{label} [p.{pno}]" if suffix in _PDF_EXT else label
                out.extend(_chunk_text(body, src))
        self._refs_excluded = n_refs_excluded
        return out

    # ---- build --------------------------------------------------------------- #
    def build(self) -> None:
        t0 = time.time()
        items = self._collect()
        self._chunks = [c for c, _ in items]
        self._sources = [s for _, s in items]
        info = {"pymupdf": _have("fitz"), "pypdf": _have("pypdf")}
        if self._chunks:
            # Sparse backends.
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                analyzer="char_wb",
                ngram_range=(2, 3),
                max_features=80000,
                sublinear_tf=True,
            )
            self._matrix = self._vectorizer.fit_transform(self._chunks)
            self._bm25 = BM25Index(self._chunks)
            # Dense backend (optional; no torch, ONNX runtime only).
            if os.environ.get('CAPR_RAG_ENABLE_DENSE', '0') == '1':
                self._dense, info["dense"] = _build_dense(self._chunks)
                self._rerank, info["rerank"] = _build_reranker()
            else:
                self._dense, self._rerank = None, None
                info["dense"] = {"active": False, "reason": "disabled by default for reproducible offline indexing"}
                info["rerank"] = {"active": False, "reason": "disabled by default"}
            self._dense_ok = self._dense is not None
            info["dense_model"] = "BAAI/bge-small-zh-v1.5 + BAAI/bge-small-en-v1.5" if self._dense_ok else None
            self._rerank_ok = self._rerank is not None
            info["rerank_model"] = "BAAI/bge-reranker-base" if self._rerank_ok else None
        else:
            self._vectorizer = None
            self._matrix = None
            self._bm25 = None
            self._dense = None
            self._rerank = None
            self._dense_ok = False
            self._rerank_ok = False
        self._manifest = self._current_manifest()
        self._build_info = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "files": len({s.split(" [p.")[0] for s in self._sources}),
            "chunks": len(self._chunks),
            "refs_sections_excluded": self._refs_excluded,
            "backends": self._active_backends(),
            "details": info,
            "runtime_sec": round(time.time() - t0, 1),
        }
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        with open(INDEX_PATH, "wb") as f:
            pickle.dump(
                {
                    "chunks": self._chunks,
                    "sources": self._sources,
                    "vectorizer": self._vectorizer,
                    "matrix": self._matrix,
                    "bm25": self._bm25,
                    "dense": self._dense,
                    "dense_ok": self._dense_ok,
                    "rerank": self._rerank,
                    "rerank_ok": self._rerank_ok,
                    "manifest": self._manifest,
                    "build_info": self._build_info,
                },
                f,
            )
        _write_build_log(self._build_info)
        if self.verbose:
            bi = self._build_info
            print(
                f"[LiteratureIndex] {bi['chunks']} chunks from {bi['files']} files "
                f"| backends: {', '.join(bi['backends'])} | {bi['runtime_sec']}s"
            )

    def _load(self) -> None:
        with open(INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        self._chunks = data["chunks"]
        self._sources = data["sources"]
        self._vectorizer = data.get("vectorizer")
        self._matrix = data.get("matrix")
        self._bm25 = data.get("bm25")
        self._dense = data.get("dense")
        self._dense_ok = bool(data.get("dense_ok"))
        self._rerank = data.get("rerank")
        self._rerank_ok = bool(data.get("rerank_ok"))
        self._manifest = data.get("manifest", {})
        self._build_info = data.get("build_info", {})
        self._refs_excluded = self._build_info.get("refs_sections_excluded", 0)

    # ---- search --------------------------------------------------------------- #
    def search(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.15,
        llm=None,
    ) -> List[Hit]:
        if not self._chunks:
            return []
        queries = self._expand_query(query, llm)
        ranks: dict = {}
        for q in queries:
            self._rank_into(q, ranks, top=200)
        if not ranks:
            return []
        fused = {idx: sum(1.0 / (60.0 + r) for r in rs) for idx, rs in ranks.items()}
        cand = sorted(fused, key=fused.get, reverse=True)[:50]
        if self._rerank_ok and self._rerank is not None:
            try:
                scores = self._rerank.rerank(query, [self._chunks[i] for i in cand])
                cand = [i for _, i in sorted(zip(scores, cand), key=lambda p: p[0], reverse=True)]
            except Exception:
                pass
        max_f = fused.get(cand[0], 1e-9) if cand else 1e-9
        hits: List[Hit] = []
        for idx in cand:
            s = fused[idx] / max_f
            if s < threshold:
                continue
            hits.append(Hit(text=self._chunks[idx], source=self._sources[idx], score=s))
            if len(hits) >= k:
                break
        return hits

    def _rank_into(self, q: str, ranks: dict, top: int = 200) -> None:
        if self._bm25 is not None:
            for r, i in enumerate(self._bm25.score(q, top)):
                ranks.setdefault(i, []).append(r)
        if self._matrix is not None and self._vectorizer is not None:
            try:
                from sklearn.metrics.pairwise import cosine_similarity

                qv = self._vectorizer.transform([q])
                sims = cosine_similarity(qv, self._matrix)[0]
                order = sims.argsort()[::-1][:top]
                for r, i in enumerate(order):
                    ranks.setdefault(int(i), []).append(r)
            except Exception:
                pass
        if self._dense is not None:
            try:
                import numpy as np

                qv = self._dense.embed([q]).T
                m = self._dense.matrix
                sims = (m @ qv).ravel()
                order = np.argsort(-sims)[:top]
                for r, i in enumerate(order):
                    ranks.setdefault(int(i), []).append(r)
            except Exception:
                pass

    def _expand_query(self, q: str, llm) -> List[str]:
        if llm is None or not getattr(llm, "available", False):
            return [q]
        try:
            sys = (
                "You are a scientific literature retrieval specialist for energetic "
                "materials. Rewrite the user's question into TWO search queries that "
                "will retrieve the relevant papers: one keeping the user's original "
                "language and phrasing, one in English with technical terms. "
                "Output exactly two lines, no numbering, no extra text."
            )
            raw = llm.chat(
                [{"role": "system", "content": sys}, {"role": "user", "content": q}],
                temperature=0.2,
            )
            extra = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()][:2]
            extra = [e for e in extra if len(e) <= 120 and e != q.strip()]
            return [q] + extra[:1]  # keep cost and dilution low
        except Exception:
            return [q]

    @property
    def is_loaded(self) -> bool:
        """Whether a persisted index has been initialized for this project."""
        return INDEX_PATH.exists()

    def n_files(self) -> int:
        return len({s.split(" [p.")[0] for s in self._sources})

    def n_chunks(self) -> int:
        return len(self._chunks)

    def build_info(self) -> dict:
        return self._build_info


# --------------------------------------------------------------------------- #
# Dense backend (fastembed ONNX, no torch)
# --------------------------------------------------------------------------- #
def _have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


class DenseEncoder:
    """zh+en bilingual dense encoder (fastembed ONNX). The precomputed matrix
    is pickled with the index; the ONNX models load lazily on first search."""

    def __init__(self, matrix):
        self.matrix = matrix  # np.float32 (n_chunks, 896), L2-normalized rows
        self._zh = None
        self._en = None

    def _models(self):
        if self._zh is None:
            from fastembed import TextEmbedding

            self._zh = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
            self._en = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        return self._zh, self._en

    def embed(self, texts: List[str]):
        """Return (len(texts), 896) L2-normalized matrix (rows = texts)."""
        import numpy as np

        zh, en = self._models()
        z = np.vstack(list(zh.embed(texts))).astype(np.float32)
        e = np.vstack(list(en.embed(texts))).astype(np.float32)
        v = np.hstack([z, e])
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def _build_dense(chunks: List[str]):
    """Embed all chunks with zh+en small ONNX models; returns (DenseEncoder|None, status)."""
    try:
        from fastembed import TextEmbedding
        import numpy as np
    except Exception:
        return None, {"active": False, "reason": "fastembed not installed (pip install fastembed)"}
    try:
        zh = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
        en = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        z = np.vstack(list(zh.embed(chunks))).astype(np.float32)
        e = np.vstack(list(en.embed(chunks))).astype(np.float32)
        m = np.hstack([z, e])
        encoder = DenseEncoder(matrix=m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9))
        # NOTE: model handles are NOT stored (onnxruntime sessions are not
        # picklable); DenseEncoder loads them lazily on the first search.
        return encoder, {"active": True}
    except Exception as exc:
        return None, {"active": False, "reason": f"dense init failed: {exc}"}


def _build_reranker():
    try:
        from fastembed import TextReranker

        rr = TextReranker(model_name="BAAI/bge-reranker-base")
        return rr, {"active": True}
    except Exception as exc:
        return None, {"active": False, "reason": f"reranker unavailable: {exc}"}


def _write_build_log(info: dict) -> None:
    try:
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        with open(BUILD_LOG, "a", encoding="utf-8") as f:
            f.write(
                f"[{info.get('built_at')}] files={info.get('files')} "
                f"chunks={info.get('chunks')} refs_excluded={info.get('refs_sections_excluded')} "
                f"backends={', '.join(info.get('backends', []))} "
                f"details={json.dumps(info.get('details', {}), ensure_ascii=False)} "
                f"runtime={info.get('runtime_sec')}s\n"
            )
    except Exception:
        pass


def _save_properties(chunks: List[str], sources: List[str]) -> None:
    """Best-effort: run the property extractor and persist outputs."""
    try:
        from capr_core.property_extractor import extract_from_chunks

        rows = extract_from_chunks(chunks, sources)
        if not rows:
            return
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        with open(PROPERTIES_JSON, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        with open(PROPERTIES_CSV, "w", encoding="utf-8", newline="") as f:
            import csv

            w = csv.writer(f)
            w.writerow(["source", "molecule", "property", "value", "unit"])
            for r in rows:
                w.writerow([r["source"], r["molecule"], r["property"], r["value"], r["unit"]])
    except Exception:
        pass


def check_scanned() -> int:
    """Report per-PDF text-layer character counts so the user can tell which
    PDFs are scanned (no text layer) and need OCR before indexing.

    Threshold: a PDF whose pages average < 20 extracted characters is a
    scanned/image PDF (real text pages yield hundreds of characters/page).
    """
    if not LITERATURE_DIR.exists():
        print(f"literature/ folder not found at {LITERATURE_DIR}")
        return 2
    pdfs = sorted(p for p in LITERATURE_DIR.rglob("*.pdf") if p.is_file())
    if not pdfs:
        print("No PDF files found under literature/.")
        return 0
    try:
        import fitz  # noqa: F401
        reader = "pymupdf"
    except Exception:
        try:
            from pypdf import PdfReader  # noqa: F401
            reader = "pypdf"
        except Exception:
            print("No PDF reader installed. Install: pip install pymupdf")
            return 2
    print(f"Checking {len(pdfs)} PDF(s) with {reader}:")
    print(f"{'file':<46} {'pages':>6} {'chars':>7} {'avg/page':>9}  verdict")
    print("-" * 80)
    scanned = 0
    for p in pdfs:
        try:
            if reader == "pymupdf":
                import contextlib
                import io

                with contextlib.redirect_stderr(io.StringIO()):
                    doc = fitz.open(str(p))
                    chars = sum(len(b[4]) for page in doc for b in page.get_text("blocks") if b[6] == 0)
                    pages = doc.page_count
                    doc.close()
            else:
                rd = PdfReader(str(p))
                chars = sum(len(page.extract_text() or "") for page in rd.pages)
                pages = len(rd.pages)
        except Exception as exc:
            print(f"{p.name:<46} {'?':>6} {'?':>7} {'?':>9}  ERROR {exc}")
            scanned += 1
            continue
        avg = (chars / pages) if pages else 0
        verdict = "SCANNED - needs OCR" if avg < 20 else "text layer OK"
        if avg < 20:
            scanned += 1
        print(f"{p.name:<46} {pages:>6} {chars:>7} {avg:>9.1f}  {verdict}")
    print("-" * 80)
    if scanned:
        print(
            f"{scanned} PDF(s) need OCR before indexing:\n"
            "  pip install ocrmypdf\n"
            "  ocrmypdf literature\\FILE.pdf literature\\FILE_ocr.pdf"
        )
    else:
        print("All PDFs have a readable text layer.")
    return 0


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Rebuild the literature RAG index (top-journal pipeline).")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Report per-PDF text-layer character counts to find scanned PDFs (no OCR needed to run).",
    )
    args = ap.parse_args()
    if args.check:
        raise SystemExit(check_scanned())
    idx = LiteratureIndex(rebuild=True, verbose=True)
    _save_properties(idx._chunks, idx._sources)
    print("\n" + idx.scan_summary())
    print(f"indexed: files={idx.n_files()} chunks={idx.n_chunks()}")
    print(f"build log: {BUILD_LOG}")
    if PROPERTIES_JSON.exists():
        print(f"property table: {PROPERTIES_JSON}")


if __name__ == "__main__":
    main()
