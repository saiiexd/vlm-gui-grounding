"""Feasibility test: does one real training step fit in this GPU's memory?

Runs a few real forward + backward passes with LoRA attached, at several screenshot
sizes, and records peak GPU memory and seconds per step. A configuration is only
used for training if it leaves clear headroom below the card's 6 GB.

Run:  uv run python -m screenagent.vram_gate --model 500m --edges 1024 1536 2048
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import torch
from PIL import Image

from .model import load
from .paths import PROCESSED, RESULTS
from .train import Collator, add_lora


def sample_items(turns: int, n: int, shape: tuple[int, int] | None = None) -> list[dict]:
    """Real training screenshots if they exist, otherwise a synthetic 1920x1080 image.
    With `shape`, always a synthetic image of that size: a square one is the worst case,
    because it is cut into the largest number of tiles."""
    path = PROCESSED / "train.jsonl"
    items = []
    if path.exists() and shape is None:
        for line in list(open(path))[:n]:
            r = json.loads(line)
            items.append({"image": Image.open(PROCESSED / r["image"]).convert("RGB"),
                          "targets": (r["targets"] * turns)[:turns]})
    while len(items) < n:
        items.append({"image": Image.effect_noise(shape or (1920, 1080), 60).convert("RGB"),
                      "targets": [{"instruction": "Click on the Settings button", "x": 0.5, "y": 0.5}] * turns})
    return items


def measure(model_name: str, edge: int, four_bit: bool, turns: int, steps: int, checkpointing: bool,
            scope: str = "all", shape: tuple[int, int] | None = None) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rec = {"model": model_name, "image_edge": edge, "four_bit": four_bit, "turns": turns,
           "grad_checkpoint": checkpointing, "scope": scope,
           "test_image": f"{shape[0]}x{shape[1]} synthetic" if shape else "default"}
    try:
        loaded = load(model_name, four_bit=four_bit, image_edge=edge)
        model = add_lora(loaded.model, 16, four_bit, scope)
        if checkpointing and not four_bit:
            model.gradient_checkpointing_enable()
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4)
        collate = Collator(loaded.processor)
        times, tokens = [], 0
        for it in sample_items(turns, steps, shape):
            batch = {k: v.to("cuda") for k, v in collate([it]).items()}
            tokens = max(tokens, batch["input_ids"].shape[1])
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        rec.update(ok=True, peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20),
                   reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20),
                   sec_per_step=round(sorted(times[2:])[len(times[2:]) // 2], 3),  # first steps warm up
                   max_tokens=tokens,
                   loss=round(loss.item(), 3),
                   trainable_m=round(sum(p.numel() for p in params) / 1e6, 1))
        del model, loaded, opt, batch, loss
    except torch.cuda.OutOfMemoryError:
        rec.update(ok=False, error="out of GPU memory")
    gc.collect()
    torch.cuda.empty_cache()
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="500m")
    ap.add_argument("--edges", type=int, nargs="+", default=[1024, 1536, 2048])
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--scope", choices=["all", "text"], default="all")
    ap.add_argument("--shape", type=int, nargs=2, default=None, metavar=("W", "H"))
    args = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    out = []
    for edge in args.edges:
        r = measure(args.model, edge, args.four_bit, args.turns, args.steps, args.grad_checkpoint, args.scope,
                    tuple(args.shape) if args.shape else None)
        r["gpu_total_mb"] = round(total)
        out.append(r)
        print(json.dumps(r), flush=True)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "vram_gate.json"
    old = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(old + out, indent=2))
