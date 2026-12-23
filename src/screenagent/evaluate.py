"""Score a model on ScreenSpot-v2 (or on the validation split).

For each item the model sees a screenshot and an instruction, and answers with a click.
ScreenSpot rule: the answer is correct if the click lands inside the target's box.

Every prediction is saved, so the viewer can show exactly where each model clicked.

Run (base model):       uv run python -m screenagent.evaluate --tag base
Run (fine-tuned model): uv run python -m screenagent.evaluate --tag tuned --adapter runs/<run>/best
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

from .actions import is_hit, parse_click
from .model import Loaded, load, predict
from .paths import PROCESSED, RESULTS, ROOT


def read_jsonl(path: Path) -> list[dict]:
    """Read a .jsonl file. A half-written last line (from an interrupted run) is skipped."""
    rows = []
    if path.exists():
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def val_items(limit: int | None, seed: int = 0) -> list[dict]:
    """Validation items: one instruction per held-out screenshot. They only have a
    target point (no box), so they are scored by distance, not by hit/miss."""
    import random
    rng = random.Random(seed)
    items = []
    for n, r in enumerate(read_jsonl(PROCESSED / "val.jsonl")):
        t = rng.choice(r["targets"])
        items.append({"n": n, "image": r["image"], "instruction": t["instruction"],
                      "point": [t["x"], t["y"]], "subset": r["subset"]})
    return items[:limit] if limit else items


def score_val(loaded: Loaded, limit: int = 200) -> dict:
    """Used during training to pick the best checkpoint without touching the benchmark."""
    dists, parsed = [], 0
    items = val_items(limit)
    for it in items:
        img = Image.open(PROCESSED / it["image"]).convert("RGB")
        p = parse_click(predict(loaded, img, it["instruction"]))
        if p is None:
            dists.append(math.sqrt(2))
            continue
        parsed += 1
        dists.append(math.dist(p, it["point"]))
    return {"n": len(items), "parse_rate": parsed / len(items),
            "median_dist": statistics.median(dists),
            "within_0.05": sum(d <= 0.05 for d in dists) / len(items),
            "within_0.10": sum(d <= 0.10 for d in dists) / len(items)}


def summarise(items: list[dict], preds: dict[int, dict]) -> dict:
    groups: dict[str, list[bool]] = defaultdict(list)
    for it in items:
        p = preds.get(it["n"])
        if p is None:
            continue
        for key in ("overall", it["platform"], it["element"], f"{it['platform']}_{it['element']}"):
            groups[key].append(p["hit"])
    acc = {k: {"n": len(v), "correct": sum(v), "accuracy": round(100 * sum(v) / len(v), 2)}
           for k, v in sorted(groups.items())}
    done = [preds[it["n"]] for it in items if it["n"] in preds]
    return {"accuracy": acc,
            "parse_rate": round(100 * sum(p["x"] is not None for p in done) / max(1, len(done)), 2),
            "median_ms": round(statistics.median(p["ms"] for p in done)) if done else None}


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="name for this result, e.g. base or tuned")
    ap.add_argument("--model", default="500m")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--image-edge", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    items = read_jsonl(PROCESSED / "screenspot_v2.jsonl")
    if args.limit:
        items = items[: args.limit]
    out_path = RESULTS / f"{args.tag}.predictions.jsonl"
    preds = {p["n"]: p for p in read_jsonl(out_path)}  # resume if interrupted

    loaded = load(args.model, four_bit=args.four_bit, image_edge=args.image_edge,
                  adapter=args.adapter, device=args.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with open(out_path, "a") as f:
        for i, it in enumerate(items):
            if it["n"] in preds:
                continue
            img = Image.open(PROCESSED / it["image"]).convert("RGB")
            t0 = time.perf_counter()
            raw = predict(loaded, img, it["instruction"])
            ms = (time.perf_counter() - t0) * 1000
            p = parse_click(raw)
            rec = {"n": it["n"], "raw": raw, "x": p[0] if p else None, "y": p[1] if p else None,
                   "hit": is_hit(p, it["bbox"]), "ms": round(ms)}
            preds[it["n"]] = rec
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                s = summarise(items, preds)["accuracy"]["overall"]
                print(f"{i + 1}/{len(items)}  accuracy so far {s['accuracy']}%", flush=True)

    summary = summarise(items, preds)
    summary.update({
        "tag": args.tag, "benchmark": "ScreenSpot-v2 (HongxinLi/ScreenSpot_v2)",
        "n_items": len(items), "complete": len(preds) >= len(items) and not args.limit,
        "model": loaded.name, "adapter": args.adapter, "four_bit": args.four_bit,
        "image_edge": loaded.image_edge, "device": args.device,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if args.device == "cuda" else None,
        "commit": git_commit(), "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    (RESULTS / f"{args.tag}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["accuracy"], indent=2))


if __name__ == "__main__":
    main()
