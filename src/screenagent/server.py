"""The local web app: results viewer, playground and agent console.

Every number the pages show is read from files written by evaluate.py and train.py.
If a file does not exist yet, the API says so and the page shows an empty state.

Run:  uv run python -m screenagent.server      then open http://127.0.0.1:8600
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .actions import is_hit, parse_click
from .paths import PROCESSED, RESULTS, ROOT, RUNS

WEB = ROOT / "web"
THUMBS = ROOT / "data" / "thumbs"
app = FastAPI(title="VLM GUI Grounding", docs_url=None, redoc_url=None)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- results

@app.get("/api/summary")
def summary():
    """Headline numbers for the base and the fine-tuned model (None until measured)."""
    return {"base": _json(RESULTS / "base.summary.json"),
            "tuned": _json(RESULTS / "tuned.summary.json"),
            "training": _json(RESULTS / "training.json"),
            "agent": _json(RESULTS / "agent_tasks.json")}


_bench_cache: dict = {}


@app.get("/api/benchmark")
def benchmark():
    """All benchmark items joined with both models' saved predictions."""
    files = [PROCESSED / "screenspot_v2.jsonl", RESULTS / "base.predictions.jsonl",
             RESULTS / "tuned.predictions.jsonl"]
    stamp = tuple(f.stat().st_mtime if f.exists() else 0 for f in files)
    if _bench_cache.get("stamp") != stamp:
        base = {p["n"]: p for p in _jsonl(files[1])}
        tuned = {p["n"]: p for p in _jsonl(files[2])}
        items = []
        for it in _jsonl(files[0]):
            b, t = base.get(it["n"]), tuned.get(it["n"])
            items.append({"n": it["n"], "img": it["image_id"], "w": it["width"], "h": it["height"],
                          "instruction": it["instruction"], "bbox": it["bbox"],
                          "platform": it["platform"], "source": it["source"], "element": it["element"],
                          "base": b and {k: b[k] for k in ("x", "y", "hit", "raw", "ms")},
                          "tuned": t and {k: t[k] for k in ("x", "y", "hit", "raw", "ms")}})
        _bench_cache.update(stamp=stamp, items=items)
    return {"items": _bench_cache["items"]}


@app.get("/img/bench/{image_id}")
def bench_image(image_id: str, w: int = 0):
    """A benchmark screenshot. With ?w=320 a cached small copy is returned."""
    if not image_id.isalnum():
        raise HTTPException(400)
    src = PROCESSED / "images" / "screenspot_v2" / f"{image_id}.png"
    if not src.exists():
        raise HTTPException(404)
    headers = {"Cache-Control": "public, max-age=86400"}
    if w <= 0:
        return FileResponse(src, headers=headers)
    w = min(max(w, 64), 1600)
    thumb = THUMBS / f"{image_id}_{w}.webp"
    if not thumb.exists():
        THUMBS.mkdir(parents=True, exist_ok=True)
        img = Image.open(src).convert("RGB")
        img.thumbnail((w, w * 3))
        img.save(thumb, "WEBP", quality=82)
    return FileResponse(thumb, headers=headers)


@app.get("/api/training")
def training():
    """Loss curve and validation scores of the run named in results/training.json."""
    info = _json(RESULTS / "training.json")
    if not info:
        return _live_run()
    run = RUNS / info["run"]
    return {"run": info, "log": _jsonl(run / "log.jsonl"), "evals": _jsonl(run / "evals.jsonl"),
            "config": _json(run / "config.json"), "done": _json(run / "done.json"),
            "data": _json(PROCESSED / "train_stats.json")}


def _live_run() -> dict:
    """While no run is registered yet, show the newest run that is still training."""
    runs = sorted((d for d in RUNS.glob("*/") if (d / "log.jsonl").exists() and not (d / "done.json").exists()),
                  key=lambda d: (d / "log.jsonl").stat().st_mtime)
    if not runs:
        return {"run": None}
    run, cfg = runs[-1], _json(runs[-1] / "config.json") or {}
    rows = sum(1 for _ in open(PROCESSED / "train.jsonl"))
    if cfg.get("max_train"):
        rows = min(rows, cfg["max_train"])
    total = int(rows / cfg.get("batch", 1) * cfg.get("epochs", 1) / cfg.get("accum", 8))
    log = _jsonl(run / "log.jsonl")
    from .model import MODELS
    return {"run": {"run": run.name, "live": True, "model_repo": MODELS.get(cfg.get("model"), cfg.get("model")),
                    "image_edge": cfg.get("image_edge"), "total_updates": total,
                    "updated": (run / "log.jsonl").stat().st_mtime},
            "log": log, "evals": _jsonl(run / "evals.jsonl"), "config": cfg, "done": None,
            "data": _json(PROCESSED / "train_stats.json")}


# ---------------------------------------------------------------- live model

class Clicker:
    """Holds one copy of the model. The adapter can be switched off to get the base model."""

    def __init__(self):
        self.lock = threading.Lock()
        self.loaded = None
        self.key = None
        self.info: dict = {"state": "not loaded"}

    def ensure(self):
        info = _json(RESULTS / "training.json") or {}
        adapter = RUNS / info["run"] / "best" if info.get("run") else None
        has_adapter = bool(adapter and adapter.exists())
        # Reload when a newly registered run (or a new best checkpoint) appears on disk.
        stamp = (adapter / "adapter_model.safetensors").stat().st_mtime if has_adapter and \
            (adapter / "adapter_model.safetensors").exists() else None
        key = (str(adapter) if has_adapter else None, stamp, info.get("image_edge"))
        if self.loaded is not None and key == self.key:
            return
        import torch
        from .model import load
        self.loaded = None
        # SCREENAGENT_DEVICE=cpu keeps the app off the GPU while other jobs are using it.
        device = os.environ.get("SCREENAGENT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.loaded = load(info.get("model", "500m"), image_edge=info.get("image_edge"),
                           adapter=str(adapter) if has_adapter else None, device=device)
        self.key = key
        self.info = {"state": "ready", "device": device, "model": self.loaded.name,
                     "adapter": has_adapter, "image_edge": self.loaded.image_edge}

    def ensure_locked(self):
        with self.lock:
            self.ensure()

    def click(self, image: Image.Image, instruction: str, which: str = "tuned") -> dict:
        from .model import predict
        with self.lock:
            self.ensure()
            t0 = time.perf_counter()
            if which == "base" and self.info["adapter"]:
                with self.loaded.model.disable_adapter():
                    raw = predict(self.loaded, image, instruction)
            else:
                raw = predict(self.loaded, image, instruction)
            ms = round((time.perf_counter() - t0) * 1000)
        p = parse_click(raw)
        return {"raw": raw, "x": p[0] if p else None, "y": p[1] if p else None, "ms": ms,
                "which": which if self.info["adapter"] else "base"}


clicker = Clicker()


@app.get("/api/model")
def model_info():
    return clicker.info


@app.post("/api/predict")
async def predict_endpoint(instruction: str = Form(...), image: UploadFile = File(...),
                           which: str = Form("both")):
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    await asyncio.to_thread(clicker.ensure_locked)
    # Without a trained adapter on disk there is only one model: the base model.
    names = ["base"] if not clicker.info.get("adapter") else ["base", "tuned"] if which == "both" else [which]
    out = {}
    for name in names:
        out[name] = await asyncio.to_thread(clicker.click, img, instruction, name)
    return {"width": img.width, "height": img.height, "predictions": out, "model": clicker.info}


# ---------------------------------------------------------------- agent

@app.post("/api/agent/run")
async def agent_run(body: dict):
    """Run one task in a headless browser and stream what happens, step by step."""
    from .agent import run_task

    async def stream():
        async for event in run_task(body, clicker):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/agent/tasks")
def agent_tasks():
    from .agent import TASKS, planners_available
    return {"tasks": TASKS, "planners": planners_available()}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=WEB), name="web")


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8600, log_level="warning")


if __name__ == "__main__":
    main()
