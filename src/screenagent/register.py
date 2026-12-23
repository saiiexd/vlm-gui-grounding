"""Record which training run the app should show and load.

Writes results/training.json from the run's own files, so the pages never contain
hand-typed numbers.

Run:  uv run python -m screenagent.register --run first
"""
from __future__ import annotations

import argparse
import json

import torch

from .model import MODELS
from .paths import RESULTS, RUNS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = RUNS / args.run
    cfg = json.loads((run / "config.json").read_text())
    done = json.loads((run / "done.json").read_text())
    best = json.loads((run / "best.json").read_text())
    adapter_cfg = json.loads((run / "best" / "adapter_config.json").read_text())
    out = {"run": args.run, "model": cfg["model"], "model_repo": MODELS.get(cfg["model"], cfg["model"]),
           "image_edge": cfg["image_edge"], "four_bit": cfg["four_bit"], "rank": adapter_cfg["r"],
           "hours": done["hours"], "updates": done["updates"], "screenshots_seen": done["screenshots_seen"],
           "peak_vram_mb": done["peak_vram_mb"], "trainable_params": done["trainable_params"],
           "best_checkpoint": best, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "training.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
