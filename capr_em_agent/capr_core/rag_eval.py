# -*- coding: utf-8 -*-
"""rag_eval.py - golden-set evaluation for the literature RAG (v24 P2).

Runs every question in qa_pairs/literature_golden.csv through the index and
reports retrieval quality without any LLM dependency:

  - Recall@5   : share of questions whose golden keyword appears in the top-5 hits
  - Top1       : share of questions where the golden keyword is in the #1 hit
  - Coverage   : average number of hits returned per question (of 5)
  - Backends   : which retrieval backends were actually active

Report is written to outputs/rag_eval_report.txt and printed to the console.

Run:  python -m agent.rag_eval
Golden CSV columns: question, keyword (regex, case-insensitive, searched in the
concatenated hit texts), note (optional).
Edit the CSV to match YOUR literature collection: questions that name materials
or topics you have papers on should have a keyword that provably appears in
those papers.
"""

from __future__ import annotations

import csv
import re
import time
from pathlib import Path

from capr_core.literature_rag import LiteratureIndex

HERE = Path(__file__).resolve().parent.parent
GOLDEN = HERE / "qa_pairs" / "literature_golden.csv"
REPORT = HERE / "outputs" / "rag_eval_report.txt"


def evaluate() -> dict:
    if not GOLDEN.exists():
        return {"error": f"golden set not found: {GOLDEN}"}
    idx = LiteratureIndex(verbose=False)
    if idx.n_chunks() == 0:
        return {"error": "literature index is empty - rebuild it first: python -m agent.literature_rag --rebuild"}
    rows = []
    with open(GOLDEN, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r.get("question") or "").strip():
                rows.append(r)
    total = len(rows)
    recall5 = top1 = 0
    hits_per_q: list = []
    failures: list = []
    for r in rows:
        q = r["question"].strip()
        kw = (r.get("keyword") or "").strip()
        hits = idx.search(q, k=5, threshold=0.0)
        hits_per_q.append(len(hits))
        if not kw:
            continue
        joined = "\n".join(h.text for h in hits)
        ok = re.search(kw, joined, flags=re.IGNORECASE) is not None
        if ok:
            recall5 += 1
        else:
            failures.append((q, kw, [h.source for h in hits]))
        if hits and re.search(kw, hits[0].text, flags=re.IGNORECASE):
            top1 += 1
    n_scored = max(1, total)
    res = {
        "questions": total,
        "recall_at_5": round(recall5 / n_scored, 3),
        "top1_hit_rate": round(top1 / n_scored, 3),
        "avg_hits_per_question": round(sum(hits_per_q) / n_scored, 2),
        "backends": idx._active_backends(),
        "files": idx.n_files(),
        "chunks": idx.n_chunks(),
        "failures": failures[:10],
    }
    _write_report(res)
    return res


def _write_report(res: dict) -> None:
    lines = [
        f"RAG evaluation @ {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"index: files={res.get('files')} chunks={res.get('chunks')} backends={' + '.join(res.get('backends', []))}",
        f"questions={res.get('questions')}",
        f"Recall@5      = {res.get('recall_at_5')}",
        f"Top1 hit rate = {res.get('top1_hit_rate')}",
        f"avg hits/q    = {res.get('avg_hits_per_question')}",
        "",
    ]
    fails = res.get("failures") or []
    if fails:
        lines.append("Questions whose golden keyword was NOT in the top-5 (check your literature set or the golden keyword):")
        for q, kw, srcs in fails:
            lines.append(f"  - {q}\n      keyword={kw}\n      hits={srcs}")
    else:
        lines.append("All golden questions retrieved their keyword in top-5.")
    try:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass
    print("\n".join(lines))


def main() -> None:
    res = evaluate()
    if "error" in res:
        print(res["error"])
        raise SystemExit(2)


if __name__ == "__main__":
    main()
