"""Flask web console for the CAPR energetic-material autonomous agent.

The console manages multiple conversations. Each conversation owns its own
reactive ChatSession, display history and pinned/recency metadata, all
persisted in SQLite so the sidebar survives a reload or restart. Chat turns
stream over server-sent events: reasoning and tool steps are emitted as they
happen, followed by the final answer, and design runs write their candidates
back into the originating conversation through a completion callback.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Make the project root importable when launched as `python scripts/web_chat.py`,
# including on Windows where only the scripts/ directory is on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, render_template, request, Response, stream_with_context

from capr.agent import AutonomousAgent, ChatSession, SYSTEM_PROMPT
from capr.conversation_store import ConversationStore, serialize_wire_message
from capr.design_intent import parse_design_request
from capr.llm_client import LLMClient
from capr.memory import LongTermMemory
from capr.planner import PlanningAgent
from capr.task_manager import DesignTaskManager
from capr_core.agent_core import AgentConfig

ROOT = PROJECT_ROOT
TEMPLATE_DIR = ROOT / "scripts" / "templates"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}


def now_hhmm() -> str:
    return datetime.now().strftime("%H:%M")


def _build_config(payload: dict) -> AgentConfig:
    def number(name, default=None):
        value = payload.get(name)
        if value in (None, "", "null"):
            return default
        return float(value)

    return AgentConfig(
        generation_method=str(payload.get("generation_method", "rnn")),
        preference_mode=str(payload.get("preference_mode", "Balanced")),
        required_n=int(payload.get("required_n", 50)),
        max_rounds=int(payload.get("max_rounds", 6)),
        batch_size=int(payload.get("batch_size", 0) or 0),
        sascore_max=number("sascore_max", 7.0),
        dv_min=number("dv_min", 8500.0),
        dv_max=number("dv_max"),
        tdec_min=number("tdec_min", 200.0),
        tdec_max=number("tdec_max"),
        n_scan_points=int(payload.get("n_scan_points", 501)),
        feedback_fraction=number("feedback_fraction", 0.50),
        w_low=number("w_low", 0.33),
        w_high=number("w_high", 0.67),
        feedback_training=bool(payload.get("feedback_training", False)),
        adaptive_constraints=bool(payload.get("bounded_check", False)),
        llm_policy_enabled=bool(payload.get("llm_review", False)),
        rnn_seed=int(payload.get("rnn_seed", 42)),
    )


def create_app() -> Flask:
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY (or OPENAI_API_KEY) before launching the console.")

    llm = LLMClient(
        model=os.environ.get("CAPR_MODEL", "deepseek-chat"),
        base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
        api_key=api_key,
    )
    memory = LongTermMemory(OUTPUT_DIR / "long_term_memory.sqlite")
    agent = AutonomousAgent(llm=llm, long_term_memory=memory, max_steps=8)
    planner = PlanningAgent(llm=llm)
    tasks = DesignTaskManager(OUTPUT_DIR)
    store = ConversationStore(OUTPUT_DIR / "conversations.sqlite")

    # Reactive ChatSession objects, rebuilt on demand from the stored wire.
    chat_sessions: Dict[str, ChatSession] = {}
    sessions_lock = threading.RLock()

    app = Flask(__name__, template_folder=str(TEMPLATE_DIR))
    app.config["JSON_SORT_KEYS"] = False

    def get_session(cid: str):
        with sessions_lock:
            if cid in chat_sessions:
                return chat_sessions[cid]
            conv = store.get(cid)
            if conv is None:
                return None
            cs = ChatSession(agent)
            cs.memory.messages = [
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + list(conv["wire"])
            chat_sessions[cid] = cs
            return cs

    # ------------------------------------------------------------- shared helpers
    def mol_views(result):
        return [
            {
                "smiles": mol.smiles,
                "label": mol.label,
                "feasible": (mol.properties or {}).get("is_feasible", True),
                "properties": mol.properties,
            }
            for mol in result.molecules
        ]

    def candidate_to_mol(candidate: dict):
        return {
            "smiles": candidate["smiles"],
            "label": "Structure",
            "feasible": candidate.get("feasible", True),
            "properties": {
                "Dv": candidate.get("dv"),
                "Tdec": candidate.get("tdec"),
                "SAScore": candidate.get("sa"),
                "MolWt": candidate.get("mw"),
                "CAPR": candidate.get("score"),
            },
        }

    def first_message_title(conv: dict, message: str):
        if conv["title"] in ("New chat", ""):
            return message if len(message) <= 40 else message[:40] + "..."
        return None

    # ------------------------------------------------------------------ pages
    @app.route("/")
    def landing():
        return render_template("landing.html")

    @app.route("/console")
    def console():
        return render_template("index.html")

    # ----------------------------------------------------- conversation management
    @app.route("/api/conversations", methods=["GET", "POST"])
    def conversations():
        if request.method == "POST":
            payload = request.get_json(silent=True) or {}
            title = str(payload.get("title") or "New chat")
            conv = store.create(title=title)
            return jsonify(_meta(conv))
        return jsonify(store.list_meta())

    @app.route("/api/conversations/<cid>")
    def conversation_detail(cid):
        conv = store.get(cid)
        if conv is None:
            return jsonify({"error": "conversation not found"}), 404
        return jsonify(conv)

    @app.route("/api/conversations/<cid>", methods=["DELETE"])
    def conversation_delete(cid):
        with sessions_lock:
            chat_sessions.pop(cid, None)
        if not store.delete(cid):
            return jsonify({"error": "conversation not found"}), 404
        return jsonify({"deleted": cid})

    @app.route("/api/conversations/<cid>/pin", methods=["POST"])
    def conversation_pin(cid):
        conv = store.get(cid)
        if conv is None:
            return jsonify({"error": "conversation not found"}), 404
        updated = store.set_pinned(cid, not conv["pinned"])
        return jsonify(_meta(updated))

    @app.route("/api/conversations/<cid>/rename", methods=["POST"])
    def conversation_rename(cid):
        payload = request.get_json(force=True)
        title = str(payload.get("title") or "New chat")
        updated = store.rename(cid, title)
        if updated is None:
            return jsonify({"error": "conversation not found"}), 404
        return jsonify(_meta(updated))

    def _meta(conv: dict):
        return {
            "id": conv["id"], "title": conv["title"], "pinned": conv["pinned"],
            "created_at": conv["created_at"], "updated_at": conv["updated_at"],
        }

    # ------------------------------------------------------------- streaming chat
    @app.route("/api/conversations/<cid>/run")
    def chat_run(cid):
        message = request.args.get("message", "")
        conv = store.get(cid)
        if conv is None:
            return jsonify({"error": "conversation not found"}), 404
        if not message:
            return jsonify({"error": "message is required"}), 400

        design = parse_design_request(llm, message)

        # Persist the user's message immediately so the turn survives a reload.
        user_msg = {"role": "user", "ts": now_hhmm(), "text": message}
        current = store.get(cid)
        store.save_state(
            cid, current["messages"] + [user_msg], current["wire"]
        )

        if design is not None:
            @stream_with_context
            def design_form_stream():
                bot_msg = {
                    "role": "bot", "ts": now_hhmm(), "text": design["note"],
                    "thinking": [], "molecules": [], "sources": [],
                    "design_form": {"form": design["form"], "params": design["params"]},
                }
                latest = store.get(cid)
                store.save_state(
                    cid, latest["messages"] + [bot_msg], latest["wire"]
                )
                yield "data: " + json.dumps({
                    "type": "design_form", "form": design["form"],
                    "params": design["params"], "note": design["note"],
                }) + "\n\n"

            return Response(
                design_form_stream(), mimetype="text/event-stream", headers=SSE_HEADERS
            )

        @stream_with_context
        def generate():
            event_queue: queue.Queue = queue.Queue()
            thinking: list = []

            def worker():
                try:
                    cs = get_session(cid)
                    if cs is None:
                        event_queue.put({"__error__": "conversation not found"})
                        return
                    result = cs.send(message, event_cb=event_queue.put)
                    event_queue.put({"__done__": result})
                except Exception as exc:  # serialise the failure to the stream
                    event_queue.put({"__error__": str(exc)})

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

            while True:
                item = event_queue.get()
                if "__done__" in item:
                    result = item["__done__"]
                    mols = mol_views(result)
                    cs = get_session(cid)
                    wire = [
                        serialize_wire_message(m)
                        for m in cs.memory.messages[1:]
                    ]
                    bot_msg = {
                        "role": "bot", "ts": now_hhmm(),
                        "text": result.answer, "thinking": list(thinking),
                        "molecules": mols, "sources": result.sources,
                    }
                    latest = store.get(cid)
                    title = first_message_title(latest, message)
                    store.save_state(
                        cid, latest["messages"] + [bot_msg], wire, title=title
                    )
                    yield "data: " + json.dumps({
                        "type": "done", "answer": result.answer,
                        "molecules": mols, "sources": result.sources,
                    }) + "\n\n"
                    break

                if "__error__" in item:
                    error = item["__error__"]
                    bot_msg = {
                        "role": "bot", "ts": now_hhmm(), "text": error,
                        "thinking": list(thinking), "molecules": [],
                        "sources": [], "error": True,
                    }
                    latest = store.get(cid)
                    store.save_state(
                        cid, latest["messages"] + [bot_msg], latest["wire"]
                    )
                    yield "data: " + json.dumps(
                        {"type": "error", "error": error}
                    ) + "\n\n"
                    break

                thinking.append(item)
                yield "data: " + json.dumps(item) + "\n\n"

        return Response(generate(), mimetype="text/event-stream", headers=SSE_HEADERS)

    # ------------------------------------------------------------- design submit
    @app.route("/api/design", methods=["POST"])
    def design():
        payload = request.get_json(force=True)
        cid = payload.get("conversation_id")
        if cid and store.get(cid) is None:
            return jsonify({"error": "conversation not found"}), 400
        try:
            cfg = _build_config(payload)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"invalid parameters: {exc}"}), 400

        announce = str(payload.get("announce") or "Design run completed.")

        def on_complete(task_id, candidates, meta):
            if not cid:
                return
            mols = [candidate_to_mol(c) for c in candidates]
            latest = store.get(cid)
            bot_msg = {
                "role": "bot", "ts": now_hhmm(), "text": announce,
                "thinking": [], "molecules": mols, "sources": [],
                "design": True,
            }
            store.save_state(
                cid, latest["messages"] + [bot_msg], latest["wire"]
            )

        task_id = tasks.submit(
            cfg,
            question=str(payload.get("question", "")),
            source=str(payload.get("source", "studio")),
            on_complete=on_complete,
        )
        return jsonify({"task_id": task_id, "status": "queued"})

    # ------------------------------------------------------------- task endpoints
    @app.route("/api/tasks/<task_id>")
    def task_status(task_id):
        task = tasks.get(task_id)
        if task is None:
            return jsonify({"error": "task not found"}), 404
        body = {k: v for k, v in task.items() if k not in ("candidates", "on_complete")}
        if task["status"] == "complete":
            body["candidates"] = tasks.get_result(task_id)
        return jsonify(body)

    @app.route("/api/tasks/<task_id>/cancel", methods=["POST"])
    def task_cancel(task_id):
        if not tasks.cancel(task_id):
            return jsonify({"error": "task cannot be cancelled"}), 400
        return jsonify({"task_id": task_id, "cancellation": "requested"})

    @app.route("/api/tasks/<task_id>/stream")
    def task_stream(task_id):
        task = tasks.get(task_id)
        if task is None:
            return jsonify({"error": "task not found"}), 404

        @stream_with_context
        def generate():
            q = tasks.subscribe(task_id)
            if q is None:
                yield "event: error\ndata: " + json.dumps(
                    {"error": "task not found"}
                ) + "\n\n"
                return
            snapshot = tasks.get(task_id) or {}
            yield "data: " + json.dumps({"type": "snapshot", **{
                k: v for k, v in snapshot.items()
                if k not in ("candidates", "on_complete")
            }}) + "\n\n"
            terminal = {"complete", "cancelled", "failed"}
            try:
                while True:
                    try:
                        event = q.get(timeout=15)
                    except queue.Empty:
                        yield ": keep-alive\n\n"
                        continue
                    yield "data: " + json.dumps(event) + "\n\n"
                    if event.get("type") in terminal:
                        if event.get("type") == "complete":
                            yield "data: " + json.dumps({
                                "type": "result",
                                "candidates": tasks.get_result(task_id) or [],
                            }) + "\n\n"
                        break
                    current = tasks.get(task_id) or {}
                    if current.get("status") in terminal:
                        if current.get("status") == "complete":
                            yield "data: " + json.dumps({
                                "type": "result",
                                "candidates": tasks.get_result(task_id) or [],
                            }) + "\n\n"
                        break
            finally:
                tasks.unsubscribe(task_id, q)

        return Response(generate(), mimetype="text/event-stream", headers=SSE_HEADERS)

    # ------------------------------------------------------------- misc endpoints
    @app.route("/api/reset", methods=["POST"])
    def reset():
        memory.clear()
        return jsonify({"status": "ok"})

    @app.route("/api/status")
    def status():
        from capr_core.paths import (
            PROPERTY_MODELS_DIR, GENERATOR_MODELS_DIR, INDEX_PATH, PAPERS_DIR,
        )

        paper_count = (
            len([p for p in PAPERS_DIR.iterdir() if p.is_file()])
            if PAPERS_DIR.exists() else 0
        )
        property_ready = all(
            (PROPERTY_MODELS_DIR / name).is_file()
            for name in ("dv_model.joblib", "tdec_model.joblib", "descriptor_schema.json")
        )
        generators = {
            "rnn": all(
                (GENERATOR_MODELS_DIR / "rnn" / name).is_file()
                for name in ("model.pth", "metadata.json", "vocabulary.json")
            ),
            "vae": (GENERATOR_MODELS_DIR / "vae" / "model.pt").is_file()
            and (GENERATOR_MODELS_DIR / "vae" / "metadata.json").is_file(),
            "transformer": (GENERATOR_MODELS_DIR / "transformer" / "model.pt").is_file()
            and (GENERATOR_MODELS_DIR / "transformer" / "metadata.json").is_file(),
        }
        return jsonify({
            "llm": {"model": llm.model, "available": True},
            "literature": {
                "papers": paper_count,
                "index_built": INDEX_PATH.is_file(),
            },
            "models": {"property": "ready" if property_ready else "not deployed"},
            "generators": generators,
            "memory": {"facts": memory.count()},
        })

    @app.route("/mol_image")
    def mol_image():
        from rdkit import Chem
        from rdkit.Chem import Draw
        import io
        from flask import send_file

        smiles = request.args.get("smiles", "")
        if not smiles:
            return jsonify({"error": "smiles is required"}), 400
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            from PIL import Image, ImageDraw
            img = Image.new("RGB", (300, 220), color=(245, 246, 248))
            painter = ImageDraw.Draw(img)
            painter.text((78, 102), "structure unavailable", fill=(120, 128, 138))
        else:
            img = Draw.MolToImage(mol, size=(300, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")

    @app.route("/mol3d")
    def mol3d():
        from rdkit import Chem
        from rdkit.Chem import AllChem

        smiles = request.args.get("smiles", "")
        if not smiles:
            return jsonify({"error": "smiles is required"}), 400
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return jsonify({"error": "invalid SMILES"}), 400
        mol = Chem.AddHs(mol)
        status_code = AllChem.EmbedMolecule(mol, randomSeed=42)
        if status_code != 0:
            return jsonify({"error": "could not embed molecule"}), 400
        AllChem.MMFFOptimizeMolecule(mol)
        block = Chem.MolToMolBlock(mol)
        return Response(block, mimetype="text/plain")

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, debug=False, threaded=True)
