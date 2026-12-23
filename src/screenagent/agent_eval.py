"""Measure how often the agent finishes the fixed demo tasks.

Each task is run several times with the hand-written steps, so the only thing being
tested is the click model. Success is decided by the demo page's own state.
The server must be running (it serves the demo page).

Run:  uv run python -m screenagent.agent_eval --repeats 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone

from .agent import TASKS, run_task
from .paths import RESULTS
from .server import clicker


async def one(task_id: str) -> dict:
    clicks, result = [], {"success": False, "message": "no result"}
    async for e in run_task({"task": task_id, "planner": "script"}, clicker):
        if e["type"] == "step" and e["action"] == "click":
            clicks.append({"target": e["target"], "x": e["x"], "y": e["y"]})
        elif e["type"] == "done":
            result = e
    return {"task": task_id, "success": bool(result["success"]), "message": result["message"], "clicks": clicks}


async def main(repeats: int) -> None:
    runs = []
    for t in TASKS:
        for _ in range(repeats):
            r = await one(t["id"])
            runs.append(r)
            print(r["task"], "PASS" if r["success"] else "FAIL", flush=True)
    per_task = {t["id"]: sum(r["success"] for r in runs if r["task"] == t["id"]) for t in TASKS}
    out = {"tasks": len(TASKS), "repeats": repeats, "runs": len(runs),
           "passed": sum(r["success"] for r in runs), "per_task": per_task, "planner": "script",
           "model": clicker.info, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "detail": runs}
    (RESULTS / "agent_tasks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("runs", "passed", "per_task")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    asyncio.run(main(ap.parse_args().repeats))
