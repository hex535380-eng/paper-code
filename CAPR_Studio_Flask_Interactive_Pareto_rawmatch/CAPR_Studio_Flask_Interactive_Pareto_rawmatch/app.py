from __future__ import annotations

import json
import os
import traceback
import uuid
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread

import pandas as pd
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_from_directory, url_for

from src.case_configs import CASE_CONFIGS, OUTPUT_DIR, DATA_DIR
from src.core import build_analysis, ensure_dir, export_tables, make_zip, slug, validate_config_columns
from src.plotting import generate_all_figures

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = DATA_DIR / "uploaded"
ensure_dir(OUTPUT_DIR)
ensure_dir(UPLOAD_DIR)

app = Flask(__name__)
app.secret_key = os.environ.get("CAPR_STUDIO_SECRET", "capr-studio-local-secret")
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024

RUN_CACHE: dict[str, dict] = {}
TASKS: dict[str, dict] = {}
TASK_LOCK = Lock()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _task_update(task_id: str, *, state: str | None = None, progress: int | None = None,
                 message: str | None = None, run_id: str | None = None,
                 error: str | None = None, append_log: bool = True) -> None:
    with TASK_LOCK:
        task = TASKS.setdefault(task_id, {})
        if state is not None:
            task["state"] = state
        if progress is not None:
            task["progress"] = max(0, min(100, int(progress)))
        if message is not None:
            task["message"] = message
            if append_log:
                task.setdefault("logs", []).append({"time": _now(), "message": message})
        if run_id is not None:
            task["run_id"] = run_id
        if error is not None:
            task["error"] = error
        task["updated_at"] = _now()


def _task_snapshot(task_id: str) -> dict:
    with TASK_LOCK:
        task = deepcopy(TASKS.get(task_id, {}))
    return task


def _jsonable_config(config: dict) -> dict:
    clean = deepcopy(config)
    if "data_path" in clean:
        clean["data_path"] = str(clean["data_path"])
    return clean


def _figure_meta(name: str) -> dict:
    stem = Path(name).stem
    meta = {
        "00_pareto_benchmark_dashboard": {"title": "Pareto benchmark dashboard", "category": "pareto", "summary": "Integrated comparison of UPF, CPF and CAPR selections."},
        "01_upf_vs_cpf_projection": {"title": "UPF vs CPF projection", "category": "pareto", "summary": "Side-by-side objective-space comparison of unconstrained and constrained fronts."},
        "00_case3_raw_CPF_CAPR_comparison": {"title": "Case 3 raw-Q / CPF / CAPR comparison", "category": "pareto", "summary": "Case-3 specific comparison of Q ranking under a BDE threshold."},
        "01_constraint_overview": {"title": "Constraint overview", "category": "pareto", "summary": "Objective-space map showing feasible versus infeasible samples."},
        "02_cpf_capr_selection_map": {"title": "CPF-CAPR selection map", "category": "capr", "summary": "Comparison of CPF members and CAPR top-k candidates."},
        "03_weight_scan_profile": {"title": "Weight-scan profile", "category": "capr", "summary": "Agreement and objective trends across the dense CAPR scan."},
        "04_representative_weight_atlas": {"title": "Representative-weight atlas", "category": "capr", "summary": "Distribution of dominant representative weights for preference classes."},
        "05_pareto_layers_landscape": {"title": "Pareto-layer landscape", "category": "pareto", "summary": "Feasible-domain Pareto layering with CAPR top-k overlay."},
        "06_layer_preference_matrix": {"title": "Pareto layer × preference matrix", "category": "pareto", "summary": "Layer-preference composition and CAPR enrichment."},
        "07_preference_fingerprint": {"title": "Preference fingerprint", "category": "capr", "summary": "Median normalized utilities for each preference class."},
        "08_combined_CAPR_summary_2x3": {"title": "Combined CAPR summary", "category": "capr", "summary": "Compact CAPR manuscript-style multi-panel summary."},
    }.get(stem, {"title": stem.replace('_',' '), "category": "other", "summary": "Generated figure"})
    meta["stem"] = stem
    return meta


def build_gallery_items(run_id: str, pngs: list[str], vectors: list[str]) -> list[dict]:
    vecset = set(vectors)
    items = []
    for file in pngs:
        stem = file[:-4]
        meta = _figure_meta(file)
        items.append({
            "file": file,
            "stem": stem,
            "title": meta["title"],
            "category": meta["category"],
            "summary": meta["summary"],
            "img_url": url_for("output_file", run_id=run_id, filename=file),
            "png_url": url_for("download_file", run_id=run_id, filename=file),
            "pdf_url": url_for("download_file", run_id=run_id, filename=stem + '.pdf') if stem + '.pdf' in vecset else None,
            "svg_url": url_for("download_file", run_id=run_id, filename=stem + '.svg') if stem + '.svg' in vecset else None,
            "tiff_url": url_for("download_file", run_id=run_id, filename=stem + '.tiff') if stem + '.tiff' in vecset else None,
        })
    return items


def run_analysis_from_config(config: dict, source_csv: Path | None = None, progress_cb=None) -> dict:
    def step(percent: int, message: str) -> None:
        if progress_cb:
            progress_cb(percent, message)

    step(6, "Preparing analysis configuration")
    csv_path = Path(source_csv) if source_csv else Path(config["data_path"])
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    step(12, "Reading CSV data and validating required columns")
    df = pd.read_csv(csv_path)
    missing = validate_config_columns(df, config)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Current columns: {list(df.columns)}")

    step(26, "Running CAPR engine: constraints, CPF, weight scan and sensitivity analysis")
    result = build_analysis(df, config)

    run_id = f"{slug(config.get('id', 'custom'))}_{uuid.uuid4().hex[:10]}"
    out_dir = ensure_dir(OUTPUT_DIR / run_id)
    metadata = {
        "run_id": run_id,
        "created_at": _now(),
        "config": _jsonable_config(config),
        "source_csv": str(csv_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    step(48, "Saving analysis tables and diagnostic summaries")
    table_files = export_tables(result, out_dir)

    step(68, "Generating publication-style CAPR and Pareto benchmark figures")
    figure_files = generate_all_figures(result, config, out_dir)

    step(86, "Preparing downloadable archive")
    zip_path = make_zip(
        out_dir,
        "CAPR_Studio_results",
        progress_cb=lambda p, m: step(p, m),
    )
    files = sorted([p.name for p in out_dir.iterdir() if p.is_file()])

    payload = {
        "run_id": run_id,
        "out_dir": out_dir,
        "summary": result["summary"],
        "config": config,
        "table_files": table_files,
        "figure_files": figure_files,
        "zip_file": zip_path.name,
        "files": files,
    }
    RUN_CACHE[run_id] = payload
    step(100, "Analysis completed; results are saved and ready to display")
    return payload


def create_analysis_task(config: dict, source_csv: Path | None = None) -> str:
    task_id = uuid.uuid4().hex[:12]
    with TASK_LOCK:
        TASKS[task_id] = {
            "task_id": task_id,
            "state": "queued",
            "progress": 1,
            "message": "Queued CAPR analysis",
            "logs": [{"time": _now(), "message": "Queued CAPR analysis"}],
            "created_at": _now(),
            "updated_at": _now(),
            "run_id": None,
            "error": None,
            "title": config.get("title", "CAPR analysis"),
        }

    def worker():
        try:
            _task_update(task_id, state="running", progress=3, message="Worker started")
            payload = run_analysis_from_config(
                deepcopy(config),
                Path(source_csv) if source_csv else None,
                progress_cb=lambda p, m: _task_update(task_id, state="running", progress=p, message=m),
            )
            _task_update(task_id, state="completed", progress=100, message="Completed", run_id=payload["run_id"])
        except Exception as exc:
            tb = traceback.format_exc()
            print(tb)
            _task_update(task_id, state="failed", progress=100, message=f"Failed: {exc}", error=tb)

    Thread(target=worker, daemon=True).start()
    return task_id


def get_run_payload(run_id: str) -> dict:
    out_dir = OUTPUT_DIR / run_id
    if not out_dir.exists():
        abort(404)
    payload = RUN_CACHE.get(run_id)
    if payload:
        return payload
    meta_path = out_dir / "metadata.json"
    summary_path = out_dir / "summary.json"
    if not meta_path.exists() or not summary_path.exists():
        abort(404)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    files = sorted([p.name for p in out_dir.iterdir() if p.is_file()])
    figure_files = [f for f in files if f.lower().endswith(".png")]
    table_files = [f for f in files if f.lower().endswith(".csv") or f.lower().endswith(".json")]
    payload = {
        "run_id": run_id,
        "out_dir": out_dir,
        "summary": summary,
        "config": meta.get("config", {}),
        "figure_files": figure_files,
        "table_files": table_files,
        "zip_file": "CAPR_Studio_results.zip" if (out_dir / "CAPR_Studio_results.zip").exists() else None,
        "files": files,
    }
    RUN_CACHE[run_id] = payload
    return payload


def _build_custom_config_from_form(csv_path: Path, columns: list[str]) -> dict:
    constraints_json = request.form.get("constraints_json", "[]")
    try:
        constraints = json.loads(constraints_json)
    except Exception:
        constraints = []
    cleaned_constraints = []
    for con in constraints:
        if not con.get("column"):
            continue
        cleaned_constraints.append({
            "column": con["column"],
            "op": con.get("op", ">="),
            "threshold": float(con.get("threshold", 0)),
            "label": con.get("label") or f"{con['column']} {con.get('op', '>=')} {con.get('threshold', 0)}",
            "direction": con.get("direction", "max"),
        })
    main_col = request.form.get("main_col")
    aux_col = request.form.get("aux_col")
    if not main_col or not aux_col:
        raise ValueError("Please select both main and auxiliary objectives.")
    if main_col == aux_col:
        raise ValueError("Main and auxiliary objectives must be different columns.")
    if main_col not in columns or aux_col not in columns:
        raise ValueError("Selected objective columns were not found in the uploaded CSV.")
    title = request.form.get("title") or "Custom CAPR analysis"
    main_label = request.form.get("main_label") or main_col
    aux_label = request.form.get("aux_label") or aux_col
    name_col = request.form.get("name_col") or None
    smiles_col = request.form.get("smiles_col") or None
    if name_col == "__none__":
        name_col = None
    if smiles_col == "__none__":
        smiles_col = None

    cfg = {
        "id": "custom",
        "title": title,
        "subtitle": "User-defined constraint-aware preference ranking",
        "description": "Custom CAPR analysis on an uploaded CSV dataset.",
        "data_path": csv_path,
        "name_col": name_col,
        "smiles_col": smiles_col,
        "constraints": cleaned_constraints,
        "main_objective": {"column": main_col, "direction": request.form.get("main_dir", "max"), "label": main_label, "unit": ""},
        "aux_objective": {"column": aux_col, "direction": request.form.get("aux_dir", "min"), "label": aux_label, "unit": ""},
        "preference_labels": {
            "low": f"{aux_col}_preferred",
            "middle": "balance",
            "high": f"{main_col}_preferred",
        },
        "preference_display": {
            f"{aux_col}_preferred": f"{aux_label} preferred",
            "balance": "Balanced",
            f"{main_col}_preferred": f"{main_label} preferred",
        },
        "n_scan": int(request.form.get("n_scan", 501)),
        "w_low": float(request.form.get("w_low", 0.33)),
        "w_high": float(request.form.get("w_high", 0.67)),
        "figure_layout": "custom",
    }
    if cfg["w_low"] >= cfg["w_high"]:
        raise ValueError("W_LOW must be smaller than W_HIGH.")
    return cfg


@app.route("/")
def index():
    cards = []
    for cid, cfg in CASE_CONFIGS.items():
        df_shape = None
        try:
            df_shape = pd.read_csv(cfg["data_path"], nrows=5).shape
        except Exception:
            pass
        cards.append({"id": cid, "config": cfg, "preview_shape": df_shape})
    return render_template("index.html", cases=cards)


@app.route("/runs")
def runs_archive():
    runs = []
    for out_dir in sorted([p for p in OUTPUT_DIR.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True):
        meta_path = out_dir / "metadata.json"
        summary_path = out_dir / "summary.json"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        except Exception:
            continue
        runs.append({"run_id": out_dir.name, "summary": summary, "created_at": meta.get("created_at", ""), "n_files": len(list(out_dir.iterdir()))})
    return render_template("runs.html", runs=runs)


@app.route("/case/<case_id>")
def case_page(case_id):
    cfg = CASE_CONFIGS.get(case_id)
    if cfg is None:
        abort(404)
    preview = pd.read_csv(cfg["data_path"], nrows=8)
    columns = list(pd.read_csv(cfg["data_path"], nrows=1).columns)
    return render_template("case.html", case_id=case_id, config=cfg, preview=preview, columns=columns)


@app.route("/run-case/<case_id>", methods=["POST"])
def run_case(case_id):
    cfg = deepcopy(CASE_CONFIGS.get(case_id))
    if cfg is None:
        abort(404)
    try:
        cfg["n_scan"] = int(request.form.get("n_scan", cfg.get("n_scan", 501)))
        cfg["w_low"] = float(request.form.get("w_low", cfg.get("w_low", 0.33)))
        cfg["w_high"] = float(request.form.get("w_high", cfg.get("w_high", 0.67)))
        if cfg["w_low"] >= cfg["w_high"]:
            raise ValueError("W_LOW must be smaller than W_HIGH.")
        task_id = create_analysis_task(cfg)
        return redirect(url_for("progress", task_id=task_id))
    except Exception as exc:
        flash(f"Run failed: {exc}", "error")
        traceback.print_exc()
        return redirect(url_for("case_page", case_id=case_id))


@app.route("/custom", methods=["GET", "POST"])
def custom():
    if request.method == "GET":
        return render_template("custom.html")
    try:
        file = request.files.get("csv_file")
        if not file or not file.filename:
            raise ValueError("Please upload a CSV file.")
        if not file.filename.lower().endswith(".csv"):
            raise ValueError("Only CSV files are supported in this version.")
        fname = f"custom_{uuid.uuid4().hex[:8]}_{slug(file.filename)}"
        csv_path = UPLOAD_DIR / fname
        file.save(csv_path)
        df = pd.read_csv(csv_path, nrows=1)
        columns = list(df.columns)
        cfg = _build_custom_config_from_form(csv_path, columns)
        task_id = create_analysis_task(cfg, source_csv=csv_path)
        return redirect(url_for("progress", task_id=task_id))
    except Exception as exc:
        flash(f"Custom analysis failed: {exc}", "error")
        traceback.print_exc()
        return redirect(url_for("custom"))


@app.route("/progress/<task_id>")
def progress(task_id):
    task = _task_snapshot(task_id)
    if not task:
        abort(404)
    return render_template("progress.html", task=task)


@app.route("/api/task/<task_id>")
def api_task(task_id):
    task = _task_snapshot(task_id)
    if not task:
        abort(404)
    payload = dict(task)
    if task.get("state") == "completed" and task.get("run_id"):
        run_id = task["run_id"]
        payload["results_url"] = url_for("results", run_id=run_id)
        try:
            run_payload = get_run_payload(run_id)
            pngs = [f for f in run_payload["files"] if f.lower().endswith(".png")]
            payload["preview_figures"] = [
                {"name": f, "url": url_for("output_file", run_id=run_id, filename=f)}
                for f in pngs[:4]
            ]
        except Exception:
            payload["preview_figures"] = []
    return jsonify(payload)


@app.route("/results/<run_id>")
def results(run_id):
    payload = get_run_payload(run_id)
    pngs = [f for f in payload["files"] if f.lower().endswith(".png")]
    csvs = [f for f in payload["files"] if f.lower().endswith(".csv")]
    vectors = [f for f in payload["files"] if f.lower().endswith((".pdf", ".svg", ".tiff"))]
    gallery_items = build_gallery_items(payload["run_id"], pngs, vectors)
    return render_template("results.html", payload=payload, pngs=pngs, csvs=csvs, vectors=vectors, gallery_items=gallery_items)


@app.route("/outputs/<run_id>/<path:filename>")
def output_file(run_id, filename):
    out_dir = OUTPUT_DIR / run_id
    if not out_dir.exists():
        abort(404)
    return send_from_directory(out_dir, filename, as_attachment=False)


@app.route("/download/<run_id>/<path:filename>")
def download_file(run_id, filename):
    out_dir = OUTPUT_DIR / run_id
    if not out_dir.exists():
        abort(404)
    return send_from_directory(out_dir, filename, as_attachment=True)


@app.route("/health")
def health():
    return {"status": "ok", "cases": list(CASE_CONFIGS.keys()), "tasks": len(TASKS)}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
