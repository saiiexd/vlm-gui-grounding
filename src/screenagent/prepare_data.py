"""Turn the downloaded parquet shards into plain files the trainer can read fast.

Input  : data/raw/aguvis/<subset>/*.parquet   (screenshots + instruction/action pairs)
         data/raw/screenspot_v2/*.parquet     (the benchmark; never used for training)
Output : data/processed/train.jsonl, val.jsonl, screenspot_v2.jsonl
         data/processed/images/<split>/<id>.jpg

Only plain ``click`` actions are kept. Double-click, drag and so on are dropped,
because the benchmark measures single clicks and the project should do one thing well.

Run:  uv run python -m screenagent.prepare_data
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import Counter

import pyarrow.parquet as pq
from PIL import Image

from .actions import parse_click
from .paths import PROCESSED, RAW

MAX_SIDE = 1536  # screenshots are stored no larger than this; training resizes further
VAL_FRACTION = 0.03


def fingerprint(img: Image.Image) -> str:
    """A 64-bit 'difference hash': shrink to 9x8 grey pixels and record, for each pixel,
    whether it is brighter than its right neighbour. Two copies of the same screenshot get
    the same value even if one was resized or saved in another format."""
    px = list(img.convert("L").resize((9, 8), Image.BILINEAR).tobytes())
    bits = "".join("1" if px[r * 9 + c] > px[r * 9 + c + 1] else "0" for r in range(8) for c in range(8))
    return f"{int(bits, 2):016x}"


def _save(img_bytes: bytes, out_path) -> tuple[int, int, str]:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    fp = fingerprint(img)
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    img.save(out_path, "JPEG", quality=90)
    return w, h, fp


def prepare_train(seed: int = 0) -> None:
    rng = random.Random(seed)
    img_dir = PROCESSED / "images" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, stats = [], Counter()
    for shard in sorted((RAW / "aguvis").glob("*/*.parquet")):
        subset = shard.parent.name
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=32, columns=["images", "texts"]):
            for images, texts in zip(batch.column("images").to_pylist(), batch.column("texts").to_pylist()):
                if not images or len(images) != 1 or not images[0].get("bytes"):
                    stats["skipped_image"] += 1
                    continue
                targets = []
                for t in texts:
                    a = t["assistant"].strip()
                    if not a.startswith("click("):
                        continue
                    p = parse_click(a)
                    if p is None or not (0 <= p[0] <= 1 and 0 <= p[1] <= 1):
                        stats["bad_coords"] += 1
                        continue
                    targets.append({"instruction": t["user"].strip(), "x": p[0], "y": p[1]})
                if not targets:
                    stats["no_click_turns"] += 1
                    continue
                data = images[0]["bytes"]
                uid = hashlib.sha1(data).hexdigest()[:16]
                path = img_dir / f"{uid}.jpg"
                try:
                    if path.exists():  # written by an earlier run: reuse it
                        saved = Image.open(path)
                        w, h, fp = saved.width, saved.height, fingerprint(saved)
                    else:
                        w, h, fp = _save(data, path)
                except Exception:
                    stats["bad_image"] += 1
                    continue
                rows.append({"id": uid, "image": f"images/train/{uid}.jpg", "subset": subset,
                             "width": w, "height": h, "fp": fp, "targets": targets})
                stats[f"kept_{subset}"] += 1
        print(f"{shard.parent.name}/{shard.name}: total kept {len(rows)}", flush=True)

    # The same screenshot often appears in several rows, each with other instructions.
    # Merge them into one entry, so no instruction is lost and no screenshot can end up
    # in both the training and the validation split.
    merged: dict[str, dict] = {}
    for r in rows:
        if r["id"] in merged:
            known = {(t["instruction"], t["x"], t["y"]) for t in merged[r["id"]]["targets"]}
            merged[r["id"]]["targets"] += [t for t in r["targets"]
                                           if (t["instruction"], t["x"], t["y"]) not in known]
        else:
            merged[r["id"]] = r
    unique = list(merged.values())
    rng.shuffle(unique)
    n_val = max(100, int(len(unique) * VAL_FRACTION))
    val, train = unique[:n_val], unique[n_val:]
    for name, part in (("train", train), ("val", val)):
        with open(PROCESSED / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    stats["train_screenshots"], stats["val_screenshots"] = len(train), len(val)
    stats["train_click_targets"] = sum(len(r["targets"]) for r in train)
    (PROCESSED / "train_stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2))
    print(json.dumps(dict(sorted(stats.items())), indent=2))


def prepare_benchmark() -> None:
    img_dir = PROCESSED / "images" / "screenspot_v2"
    img_dir.mkdir(parents=True, exist_ok=True)
    out, stats = [], Counter()
    for shard in sorted((RAW / "screenspot_v2").glob("*.parquet")):
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=16):
            for r in batch.to_pylist():
                data = r["image"]["bytes"]
                uid = hashlib.sha1(data).hexdigest()[:16]
                path = img_dir / f"{uid}.png"
                img = Image.open(io.BytesIO(data)).convert("RGB")
                if not path.exists():
                    img.save(path, "PNG", compress_level=1)  # fast to write; size matters less than time
                w, h = img.size
                platform = {"windows": "desktop", "macos": "desktop", "ios": "mobile",
                            "android": "mobile"}.get(r["data_source"], "web")
                out.append({"n": len(out), "image_id": uid, "image": f"images/screenspot_v2/{uid}.png",
                            "width": w, "height": h, "fp": fingerprint(img), "instruction": r["instruction"],
                            "bbox": [float(v) for v in r["bbox"]], "element": r["data_type"],
                            "source": r["data_source"], "platform": platform,
                            "file_name": r["file_name"]})
                stats[f"{platform}_{r['data_type']}"] += 1
    with open(PROCESSED / "screenspot_v2.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(len(out), "benchmark items", dict(sorted(stats.items())))


def check_no_overlap() -> None:
    """Stop if a benchmark screenshot also appears in the training or validation data.

    Two checks: identical file bytes, and identical visual fingerprint (which also
    catches a copy that was resized or re-saved). The result is written to a file.
    """
    def col(name, key):
        return {json.loads(line)[key] for line in open(PROCESSED / name)}
    same_bytes = col("screenspot_v2.jsonl", "image_id") & (col("train.jsonl", "id") | col("val.jsonl", "id"))
    same_look = col("screenspot_v2.jsonl", "fp") & (col("train.jsonl", "fp") | col("val.jsonl", "fp"))
    report = {"benchmark_screenshots": len(col("screenspot_v2.jsonl", "image_id")),
              "identical_files": len(same_bytes), "identical_fingerprints": len(same_look),
              "fingerprints": sorted(same_look)}
    (PROCESSED / "overlap_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert not same_bytes, "benchmark screenshots found in the training data"
    if same_look:
        print("WARNING: look at the screenshots with these fingerprints before trusting the result")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["train", "benchmark"])
    args = ap.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if args.only != "train":
        prepare_benchmark()
    if args.only != "benchmark":
        prepare_train()
    if args.only is None:
        check_no_overlap()
