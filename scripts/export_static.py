"""Write the data for the static (recorded) copy of the interface into site/.

The online demo has no server and no model. It shows the same pages from files:
  site/data/*.json   the answers of /api/summary, /api/benchmark, /api/training,
                     /api/agent/tasks and /api/model
  site/img/s, l      benchmark screenshots, 360 px and 1200 px wide
  site/data/agent_run_<task>.json   one recorded run per agent task (optional)

Needs data/processed and runs/<run> (not in git), so it is run locally and site/ is
committed. Nothing in results/ is changed.

Run:  .venv/bin/python scripts/export_static.py
      .venv/bin/python scripts/export_static.py --record-agent http://127.0.0.1:8600
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from PIL import Image

from screenagent import server
from screenagent.agent import TASKS
from screenagent.paths import PROCESSED, RESULTS, ROOT

SITE = ROOT / "site"
SIZES = {"s": (360, 70), "l": (1200, 75)}  # folder: (width, WebP quality)


def write(name: str, obj) -> None:
    text = json.dumps(obj, separators=(",", ":"))
    if "/home/" in text or "/run/media" in text:
        raise SystemExit(f"{name}: contains a local path, not written")
    (SITE / "data" / name).write_text(text)
    print(f"data/{name}  {len(text) / 1024:.0f} KB")


def images(ids: set[str]) -> None:
    for folder, (w, q) in SIZES.items():
        out = SITE / "img" / folder
        out.mkdir(parents=True, exist_ok=True)
        for image_id in sorted(ids):
            dst = out / f"{image_id}.webp"
            if dst.exists():
                continue
            img = Image.open(PROCESSED / "images" / "screenspot_v2" / f"{image_id}.png").convert("RGB")
            img.thumbnail((w, w * 3))
            img.save(dst, "WEBP", quality=q, method=6)
        print(f"img/{folder}  {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.1f} MB")


def record_agent(base_url: str) -> None:
    """Run each task once on the running local app and keep the events it streams.
    The clicks must equal the measured ones in results/agent_tasks.json."""
    measured = {}
    for run in json.loads((RESULTS / "agent_tasks.json").read_text())["detail"]:
        measured.setdefault(run["task"], run)
    for task in TASKS:
        req = urllib.request.Request(f"{base_url}/api/agent/run", method="POST",
                                     data=json.dumps({"task": task["id"], "planner": "script"}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            events = [json.loads(line[6:]) for line in r.read().decode().split("\n\n") if line.startswith("data: ")]
        clicks = [{"target": e["target"], "x": e["x"], "y": e["y"]} for e in events
                  if e["type"] == "step" and e["action"] == "click"]
        want = measured[task["id"]]
        if clicks != want["clicks"] or bool(events[-1].get("success")) != want["success"]:
            raise SystemExit(f"{task['id']}: this run differs from results/agent_tasks.json, not written")
        write(f"agent_run_{task['id']}.json", {"task": task["id"], "events": events})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-agent", metavar="URL", help="address of the running local app")
    args = ap.parse_args()
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    bench = server.benchmark()
    write("summary.json", server.summary())
    write("benchmark.json", bench)
    write("training.json", server.training())
    write("agent_tasks.json", {"tasks": TASKS, "planners": [
        {"id": "script", "label": "Fixed steps", "note": "Steps written by hand. Only the clicking is done by a model."}]})
    write("model.json", {"state": "static"})
    images({i["img"] for i in bench["items"]})
    if args.record_agent:
        record_agent(args.record_agent.rstrip("/"))


if __name__ == "__main__":
    main()
