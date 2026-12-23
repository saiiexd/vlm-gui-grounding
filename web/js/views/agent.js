// Agent: watch the click model operate a browser, one step at a time.
import { h, getJSON, STATIC } from "../dom.js";
import { stage } from "../stage.js";
import { refreshModelChip } from "../app.js";

export default async function (root) {
  const { tasks, planners } = await getJSON("/api/agent/tasks");
  const sum = await getJSON("/api/summary");
  let task = tasks[0], planner = planners[0].id, running = false, aborter = null;

  const url = h("div", { class: "url", text: "about:blank" });
  const screen = h("div", {}, h("div", { class: "stage", style: { aspectRatio: "16 / 10" } },
    h("p", { class: "sub", style: { padding: "0 24px", textAlign: "center" }, text: STATIC ? "Choose a task and press Replay. These are recordings of the local app: one screenshot after each step."
      : "Choose a task and press Run. The browser is headless: what you see here is a screenshot after each step." })));
  const steps = h("div", { class: "steps", "aria-live": "polite" });
  const outcome = h("div", {});
  const idle = STATIC ? "Replay recorded run" : "Run task";
  const runBtn = h("button", { class: "btn btn-primary", type: "button", text: idle, onclick: run });
  const taskList = h("div", { class: "task-list" }, tasks.map((t) => h("button", { class: "task", type: "button",
    "aria-pressed": String(t.id === task.id), onclick: (e) => { task = t; [...taskList.children].forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); } }, t.goal)));
  const plannerNote = h("p", { class: "sub", text: planners[0].note });
  const plannerSel = h("select", { class: "field", id: "ag-planner", onchange: (e) => { planner = e.target.value; plannerNote.textContent = planners.find((p) => p.id === planner).note; } },
    planners.map((p) => h("option", { value: p.id, text: p.label })));

  root.append(h("div", { class: "page-head" }, h("div", {},
    h("p", { class: "eyebrow", text: "Browser agent" }),
    h("h1", { class: "page-title", text: "Agent" }),
    h("p", { class: "sub", text: "A planner writes each step in words. The click model reads only the screenshot and decides where to click. It never sees the page's code." }))),
    h("div", { class: "split" },
      h("div", { class: "card panel" },
        h("div", {}, h("span", { class: "lab", text: "Task (on a built-in demo workspace)" }), taskList),
        h("div", {}, h("label", { class: "lab", for: "ag-planner", text: "Who plans the steps" }), plannerSel, plannerNote),
        runBtn, outcome,
        h("div", {}, h("span", { class: "lab", text: "Steps" }), steps)),
      h("div", {}, h("div", { class: "browser" }, h("div", { class: "browser-bar" }, h("div", { class: "dots" }, h("i"), h("i"), h("i")), url), screen),
        sum.agent ? h("p", { class: "sub", style: { marginTop: "12px" }, text: `Measured: ${sum.agent.passed} of ${sum.agent.runs} task runs passed with fixed steps (${sum.agent.tasks} tasks × ${sum.agent.repeats} repeats).` }) : null)));

  let frame = null, lastClick = null;
  function drawFrame() {
    if (!frame) return;
    const st = stage({ src: frame.img, w: frame.width, h: frame.height, tuned: lastClick, live: !!lastClick });
    st.style.border = "0"; st.style.borderRadius = "0";
    screen.replaceChildren(st);
    url.textContent = frame.url;
  }

  function addStep(e) {
    const text = e.action === "click" ? `Click “${e.target}”` : e.action === "type" ? `Type “${e.text}”` : e.action === "press" ? `Press ${e.key}` : `Unknown step`;
    const detail = e.action === "click"
      ? (e.x != null ? `${e.model === "tuned" ? "fine-tuned" : "base"} model → ${e.x.toFixed(3)}, ${e.y.toFixed(3)} · ${e.ms} ms` : `no usable answer: ${e.raw}`)
      : e.planner === "script" ? "keyboard, from the fixed steps" : "keyboard, from the planner";
    steps.append(h("div", { class: `step ${e.ok ? "ok" : "bad"}` }, h("span", { class: "i", text: String(e.i).padStart(2, "0") }),
      h("div", {}, h("div", { class: "t", text }), h("div", { class: "d", text: detail }))));
    steps.scrollTop = steps.scrollHeight;
  }

  async function handle(e) {
    if (e.type === "frame") { frame = e; drawFrame(); lastClick = null; }
    else if (e.type === "step") { addStep(e); if (e.action === "click" && e.x != null) { lastClick = { x: e.x, y: e.y }; drawFrame(); await new Promise((ok) => setTimeout(ok, 700)); } }
    else if (e.type === "done") outcome.replaceChildren(h("div", { class: `outcome ${e.success === true ? "pass" : e.success === false ? "fail" : ""}`, role: "status", text: e.message }));
  }

  async function run() {
    if (running) { aborter?.abort(); return; }
    running = true; runBtn.textContent = "Stop"; steps.replaceChildren(); outcome.replaceChildren(); lastClick = null;
    aborter = new AbortController();
    try {
      if (STATIC) {
        // Recorded events of one real run of the local app, replayed at a watchable pace.
        const { events } = await getJSON(`/api/agent/run/${task.id}`);
        for (const e of events) {
          if (aborter.signal.aborted) break;
          await handle(e);
          if (e.type === "frame") await new Promise((ok) => setTimeout(ok, 600));
        }
        return;
      }
      const r = await fetch("/api/agent/run", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task: task.id, planner }), signal: aborter.signal });
      if (!r.ok) throw new Error(`server answered ${r.status}`);
      const reader = r.body.getReader(), dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop();
        for (const part of parts) {
          if (!part.startsWith("data: ")) continue;
          await handle(JSON.parse(part.slice(6)));
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") outcome.replaceChildren(h("div", { class: "outcome fail", role: "alert", text: `Run failed: ${err.message}` }));
    } finally { running = false; runBtn.textContent = idle; refreshModelChip(); }
  }
  return () => aborter?.abort();
}
