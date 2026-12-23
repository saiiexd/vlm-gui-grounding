"""A small browser agent built around the click model.

Two separate jobs, done by two separate parts:
- The PLANNER decides the next step in words ("click the Settings link").
- The CLICKER (the fine-tuned model) looks at the screenshot and turns those words
  into a point on the screen. It never sees the page's HTML.

Planner choices
- "script": the steps were written by hand for a fixed task. No model plans anything.
- "ollama": a local language model plans. It is given the task and the visible labels
  on the page as text (no positions), and writes the next step.

The browser is a headless Chromium owned by this process (Playwright). The agent never
touches the real desktop.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import urllib.request
from typing import AsyncIterator

from PIL import Image

VIEWPORT = {"width": 1280, "height": 800}
DEMO = "http://127.0.0.1:8600/demo/index.html"
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
PLANNER_MODEL = os.environ.get("SCREENAGENT_PLANNER", "qwen3:4b-instruct")
MAX_STEPS = 8

# Fixed demo tasks. "check" is JavaScript run in the page afterwards; it reads the demo
# app's own state, so success is decided by the page and not by the agent.
TASKS = [
    {"id": "dark-mode", "goal": "Turn on dark mode in the settings.", "url": DEMO,
     "steps": [{"action": "click", "target": "Settings"},
               {"action": "click", "target": "the Dark mode switch"}],
     "check": "window.app.state.dark === true"},
    {"id": "search", "goal": "Search the workspace for \"invoice\".", "url": DEMO,
     "steps": [{"action": "click", "target": "the search box"},
               {"action": "type", "text": "invoice"}, {"action": "press", "key": "Enter"}],
     "check": "window.app.state.lastSearch === 'invoice'"},
    {"id": "new-project", "goal": "Create a new project called \"Launch plan\".", "url": DEMO,
     "steps": [{"action": "click", "target": "Projects"},
               {"action": "click", "target": "the New project button"},
               {"action": "type", "text": "Launch plan"},
               {"action": "click", "target": "the Create button"}],
     "check": "window.app.state.projects.some(p => p.name === 'Launch plan')"},
    {"id": "upgrade", "goal": "Open billing and choose the Team plan.", "url": DEMO,
     "steps": [{"action": "click", "target": "Billing"},
               {"action": "click", "target": "Choose Team plan button"}],
     "check": "window.app.state.plan === 'team'"},
    {"id": "invite", "goal": "Invite maya@example.com to the workspace.", "url": DEMO,
     "steps": [{"action": "click", "target": "Members"},
               {"action": "click", "target": "the email address field"},
               {"action": "type", "text": "maya@example.com"},
               {"action": "click", "target": "Send invite button"}],
     "check": "window.app.state.invites.includes('maya@example.com')"},
]


def planners_available() -> list[dict]:
    out = [{"id": "script", "label": "Fixed steps", "note": "Steps written by hand. Only the clicking is done by a model."}]
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=1.5) as r:
            names = [m["name"] for m in json.load(r).get("models", [])]
        if PLANNER_MODEL in names:
            out.append({"id": "ollama", "label": f"Local planner ({PLANNER_MODEL})",
                        "note": "A local language model reads the visible labels as text and writes each step."})
    except Exception:
        pass
    return out


PLANNER_SYSTEM = """You operate a web browser to finish a task, one step at a time.
Reply with ONE JSON object and nothing else. Allowed forms:
{"action": "click", "target": "<short description of the visible element to click>"}
{"action": "type", "text": "<text to type into the focused field>"}
{"action": "press", "key": "Enter"}
{"action": "done"}
Rules: click a field before typing into it. Use the labels you are given. Say done as soon as the task is finished."""

LABELS_JS = """() => [...document.querySelectorAll('a,button,input,select,textarea,[role=button],[role=switch],[role=tab]')]
  .filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && r.top < innerHeight && r.bottom > 0; })
  .map(e => (e.getAttribute('aria-label') || e.innerText || e.placeholder || e.value || '').trim().replace(/\\s+/g, ' ').slice(0, 60))
  .filter(Boolean).slice(0, 60)"""


def _ask_ollama(goal: str, title: str, labels: list[str], history: list[dict]) -> dict:
    user = (f"Task: {goal}\nPage title: {title}\nVisible labels: {json.dumps(labels)}\n"
            f"Steps already done: {json.dumps(history)}\nNext step?")
    body = json.dumps({"model": PLANNER_MODEL, "stream": False, "format": "json", "think": False,
                       "options": {"temperature": 0},
                       "messages": [{"role": "system", "content": PLANNER_SYSTEM},
                                    {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(json.load(r)["message"]["content"])


async def _frame(page) -> tuple[str, Image.Image]:
    png = await page.screenshot(type="png")
    img = Image.open(io.BytesIO(png)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), img


async def run_task(body: dict, clicker) -> AsyncIterator[dict]:
    """Yields events: frame, step, done. See web/js/views/agent.js for how they are shown."""
    from playwright.async_api import async_playwright

    task = next((t for t in TASKS if t["id"] == body.get("task")), None)
    planner = body.get("planner", "script")
    if task is None:
        task = {"id": "custom", "goal": body.get("goal", ""), "url": body.get("url") or DEMO,
                "steps": body.get("steps", []), "check": None}
    if planner == "script" and not task["steps"]:
        yield {"type": "done", "success": None, "message": "No steps were given for this task."}
        return

    async with async_playwright() as pw:
        kwargs = {}
        if os.environ.get("SCREENAGENT_CHROME"):
            kwargs["executable_path"] = os.environ["SCREENAGENT_CHROME"]
        browser = await pw.chromium.launch(**kwargs)
        try:
            page = await browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
            await page.goto(task["url"], wait_until="load")
            data, img = await _frame(page)
            yield {"type": "frame", "img": data, "url": page.url, **VIEWPORT}
            history: list[dict] = []
            for i in range(MAX_STEPS):
                if planner == "script":
                    if i >= len(task["steps"]):
                        break
                    step = task["steps"][i]
                else:
                    labels = await page.evaluate(LABELS_JS)
                    try:
                        step = await asyncio.to_thread(_ask_ollama, task["goal"], await page.title(), labels, history)
                    except Exception as err:
                        yield {"type": "done", "success": False, "message": f"The planner failed: {err}"}
                        return
                action = step.get("action")
                if action == "done":
                    break
                event = {"type": "step", "i": i + 1, "action": action, "planner": planner}
                if action == "click":
                    pred = await asyncio.to_thread(clicker.click, img, step.get("target", ""), "tuned")
                    event.update(target=step.get("target", ""), x=pred["x"], y=pred["y"], raw=pred["raw"],
                                 ms=pred["ms"], model=pred["which"])
                    if pred["x"] is None:
                        yield {**event, "ok": False}
                        yield {"type": "done", "success": False, "message": "The click model gave no usable answer."}
                        return
                    px = min(max(pred["x"], 0), 1) * VIEWPORT["width"]
                    py = min(max(pred["y"], 0), 1) * VIEWPORT["height"]
                    yield {**event, "ok": True}
                    await page.mouse.move(px, py, steps=8)
                    await page.mouse.click(px, py)
                elif action == "type":
                    await page.keyboard.type(str(step.get("text", "")), delay=25)
                    yield {**event, "text": step.get("text", ""), "ok": True}
                elif action == "press":
                    await page.keyboard.press(str(step.get("key", "Enter")))
                    yield {**event, "key": step.get("key", "Enter"), "ok": True}
                else:
                    yield {**event, "ok": False, "raw": json.dumps(step)}
                    yield {"type": "done", "success": False, "message": "The planner wrote a step that is not allowed."}
                    return
                history.append(step)
                await page.wait_for_timeout(450)
                data, img = await _frame(page)
                yield {"type": "frame", "img": data, "url": page.url, **VIEWPORT}
            if task.get("check"):
                ok = bool(await page.evaluate(task["check"]))
                yield {"type": "done", "success": ok, "steps": len(history),
                       "message": "Task finished. The page confirms the result." if ok
                       else "The steps ran, but the page does not show the expected result."}
            else:
                yield {"type": "done", "success": None, "steps": len(history),
                       "message": "Steps finished. This task has no automatic check."}
        finally:
            await browser.close()
