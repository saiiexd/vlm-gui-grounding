// Entry point: a small hash router. Each view is a module that returns a DOM node.
import { getJSON, STATIC } from "./dom.js";

const routes = {
  overview: () => import("./views/overview.js"),
  benchmark: () => import("./views/benchmark.js"),
  playground: () => import("./views/playground.js"),
  agent: () => import("./views/agent.js"),
  training: () => import("./views/training.js"),
};

const main = document.getElementById("main");
let cleanup = null;
let renderId = 0;

async function render() {
  const id = ++renderId;
  const [name = "", param] = location.hash.replace(/^#\/?/, "").split("/");
  const route = routes[name] ? name : "overview";
  document.querySelectorAll("#nav a").forEach((a) =>
    a.dataset.route === route ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (cleanup) { cleanup(); cleanup = null; }
  const mod = await routes[route]();
  if (id !== renderId) return;
  const view = document.createElement("div");
  view.className = "view";
  main.replaceChildren(view);
  try {
    const done = (await mod.default(view, param)) || null;
    // If the user moved to another page while this one was loading, tidy up at once.
    if (id !== renderId) { done?.(); return; }
    cleanup = done;
  } catch (err) {
    view.textContent = `Could not load this page: ${err.message}`;
  }
  document.title = `${route[0].toUpperCase()}${route.slice(1)} · VLM GUI Grounding`;
}

export async function refreshModelChip() {
  const chip = document.getElementById("model-chip");
  if (STATIC) { chip.textContent = "Recorded results · no live model on this site"; return; }
  try {
    const m = await getJSON("/api/model");
    chip.textContent = m.state === "ready"
      ? `${m.model.split("/").pop()} · ${m.device}${m.adapter ? " · adapter on" : " · no adapter"}`
      : "Model loads on first use";
  } catch { chip.textContent = "Server not reachable"; }
}

addEventListener("hashchange", render);
render();
refreshModelChip();
