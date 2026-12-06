from __future__ import annotations

import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_from_directory, flash
from werkzeug.utils import secure_filename

from config import UPLOAD_DIR, RESULTS_DIR, MAX_CONTENT_LENGTH, SECRET_KEY
from ml_engine.models import get_regression_models
from ml_engine.training import run_workflow, predict_external
from ml_engine.descriptors import DESCRIPTOR_LABELS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["SECRET_KEY"] = SECRET_KEY

UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

TASKS: Dict[str, Dict[str, Any]] = {}


def _allowed_csv(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() == "csv"


def _task_dir(task_id: str) -> Path:
    return RESULTS_DIR / task_id


def _upload_path(task_id: str) -> Path:
    return UPLOAD_DIR / f"{task_id}.csv"


def _set_progress(task_id: str, message: str, pct: int):
    TASKS.setdefault(task_id, {})
    TASKS[task_id].update({"message": message, "progress": int(pct)})


def _run_background(task_id: str, config: Dict[str, Any], csv_path: Path):
    try:
        TASKS[task_id].update({"status": "running", "message": "Starting workflow", "progress": 1})
        summary = run_workflow(config, csv_path, _task_dir(task_id), lambda msg, pct: _set_progress(task_id, msg, pct))
        TASKS[task_id].update({"status": "completed", "message": "Completed", "progress": 100, "summary": summary})
    except Exception as e:
        TASKS[task_id].update({"status": "failed", "message": str(e), "progress": TASKS.get(task_id, {}).get("progress", 0)})
        error_path = _task_dir(task_id) / "error.txt"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(str(e), encoding="utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("dataset")
    if not file or file.filename == "":
        flash("Please upload a CSV file.", "error")
        return redirect(url_for("index"))
    if not _allowed_csv(file.filename):
        flash("Only .csv files are supported.", "error")
        return redirect(url_for("index"))

    task_id = uuid.uuid4().hex[:12]
    filename = secure_filename(file.filename)
    csv_path = _upload_path(task_id)
    file.save(csv_path)

    try:
        preview_df = pd.read_csv(csv_path, nrows=40)
        full_head = preview_df.head(12)
    except Exception as e:
        flash(f"Could not read CSV: {e}", "error")
        return redirect(url_for("index"))

    TASKS[task_id] = {
        "status": "configured",
        "filename": filename,
        "csv_path": str(csv_path),
        "columns": list(preview_df.columns),
        "progress": 0,
        "message": "Uploaded",
    }
    return render_template(
        "configure.html",
        task_id=task_id,
        filename=filename,
        columns=list(preview_df.columns),
        preview=full_head.to_html(index=False, classes="preview-table"),
        descriptors=DESCRIPTOR_LABELS,
        models=get_regression_models(),
    )


@app.route("/start/<task_id>", methods=["POST"])
def start_task(task_id):
    if task_id not in TASKS:
        flash("Task not found.", "error")
        return redirect(url_for("index"))

    outdir = _task_dir(task_id)
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    def _get_bool(name: str, default=False):
        return request.form.get(name) == "on" or request.form.get(name) == "true" or (default and name not in request.form)

    selected_descriptors = request.form.getlist("descriptors")
    selected_models = request.form.getlist("models")
    config = {
        "smiles_col": request.form.get("smiles_col"),
        "target_col": request.form.get("target_col"),
        "id_col": request.form.get("id_col") or None,
        "canonicalize": _get_bool("canonicalize"),
        "remove_invalid": _get_bool("remove_invalid"),
        "merge_duplicates": _get_bool("merge_duplicates"),
        "descriptors": selected_descriptors,
        "model_mode": request.form.get("model_mode", "standard"),
        "models": selected_models,
        "split_mode": request.form.get("split_mode", "random"),
        "test_size": float(request.form.get("test_size", 0.2)),
        "random_state": int(request.form.get("random_state", 42)),
        "cv_folds": int(request.form.get("cv_folds", 5)),
        "run_tuning": _get_bool("run_tuning"),
        "top_k_per_descriptor": int(request.form.get("top_k_per_descriptor", 2)),
        "n_iter": int(request.form.get("n_iter", 20)),
        "y_randomization_times": int(request.form.get("y_randomization_times", 20)),
        "analysis": {
            "feature_importance": _get_bool("feature_importance"),
            "shap": _get_bool("shap"),
            "y_randomization": _get_bool("y_randomization"),
            "applicability_domain": _get_bool("applicability_domain"),
            "scaffold_validation": _get_bool("scaffold_validation"),
        },
    }
    if not config["smiles_col"] or not config["target_col"]:
        flash("Please select both SMILES and target columns.", "error")
        return redirect(url_for("index"))
    if not selected_descriptors:
        flash("Please select at least one descriptor.", "error")
        return redirect(url_for("index"))

    (outdir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    TASKS[task_id].update({"status": "queued", "config": config, "progress": 0, "message": "Queued"})
    t = threading.Thread(target=_run_background, args=(task_id, config, Path(TASKS[task_id]["csv_path"])), daemon=True)
    t.start()
    return redirect(url_for("running", task_id=task_id))


@app.route("/running/<task_id>")
def running(task_id):
    return render_template("running.html", task_id=task_id)


@app.route("/api/status/<task_id>")
def api_status(task_id):
    task = TASKS.get(task_id)
    if not task:
        summary_path = _task_dir(task_id) / "summary.json"
        if summary_path.exists():
            return jsonify({"status": "completed", "progress": 100, "message": "Completed"})
        return jsonify({"status": "not_found", "progress": 0, "message": "Task not found"}), 404
    return jsonify({k: v for k, v in task.items() if k not in {"config"}})


@app.route("/results/<task_id>")
def results(task_id):
    outdir = _task_dir(task_id)
    summary_path = outdir / "summary.json"
    if not summary_path.exists():
        error_path = outdir / "error.txt"
        error = error_path.read_text(encoding="utf-8") if error_path.exists() else "Results are not ready."
        return render_template("error.html", task_id=task_id, error=error)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    baseline_html = ""
    tuned_html = ""
    if (outdir / "baseline_results.csv").exists():
        baseline = pd.read_csv(outdir / "baseline_results.csv")
        if "status" in baseline.columns:
            baseline = baseline[baseline["status"].astype(str).str.lower() == "ok"]
        sort_col = "cv_R2" if "cv_R2" in baseline.columns else ("test_R2" if "test_R2" in baseline.columns else None)
        if sort_col and not baseline.empty:
            baseline = baseline.sort_values(sort_col, ascending=False).head(20)
        show_cols = [c for c in ["descriptor", "model", "cv_R2", "cv_MAE", "test_R2", "test_MAE", "test_RMSE"] if c in baseline.columns]
        if show_cols and not baseline.empty:
            baseline_html = baseline[show_cols].round(4).to_html(index=False, classes="result-table")
    if (outdir / "tuned_results.csv").exists():
        tuned = pd.read_csv(outdir / "tuned_results.csv")
        if "status" in tuned.columns:
            tuned = tuned[tuned["status"].astype(str).str.lower() == "ok"]
        sort_col = "test_R2" if "test_R2" in tuned.columns else ("best_cv_R2" if "best_cv_R2" in tuned.columns else ("cv_R2" if "cv_R2" in tuned.columns else None))
        if sort_col and not tuned.empty:
            tuned = tuned.sort_values(sort_col, ascending=False).head(20)
        show_cols = [c for c in ["descriptor", "model", "best_cv_R2", "cv_R2", "test_R2", "test_MAE", "test_RMSE"] if c in tuned.columns]
        if show_cols and not tuned.empty:
            tuned_html = tuned[show_cols].round(4).to_html(index=False, classes="result-table")
    return render_template("results.html", task_id=task_id, summary=summary, baseline_html=baseline_html, tuned_html=tuned_html)


@app.route("/predict/<task_id>", methods=["GET", "POST"])
def predict(task_id):
    outdir = _task_dir(task_id)
    if request.method == "GET":
        return render_template("predict.html", task_id=task_id, result_file=None)
    file = request.files.get("external")
    smiles_col = request.form.get("smiles_col", "SMILES")
    if not file or file.filename == "":
        flash("Please upload an external CSV file.", "error")
        return redirect(url_for("predict", task_id=task_id))
    ext_path = outdir / "external_input.csv"
    file.save(ext_path)
    try:
        out_path = predict_external(outdir, ext_path, smiles_col)
        return render_template("predict.html", task_id=task_id, result_file=out_path.name)
    except Exception as e:
        return render_template("predict.html", task_id=task_id, result_file=None, error=str(e))


@app.route("/download/<task_id>/<path:filename>")
def download(task_id, filename):
    return send_from_directory(_task_dir(task_id), filename, as_attachment=True)


@app.route("/figure/<task_id>/<path:filename>")
def figure(task_id, filename):
    return send_from_directory(_task_dir(task_id) / "figures", filename)


@app.route("/sample")
def sample():
    return send_from_directory(Path(__file__).resolve().parent / "sample_data", "sample_regression.csv", as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
