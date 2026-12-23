// Benchmark: every item, both models' clicks, filterable. Nothing is hidden.
import { h, fmt, getJSON, segmented, emptyState, benchImg, STATIC } from "../dom.js";
import { stage } from "../stage.js";

const PAGE = 60;

export default async function (root, param) {
  const { items } = await getJSON("/api/benchmark");
  root.append(h("div", { class: "page-head" }, h("div", {},
    h("p", { class: "eyebrow", text: "ScreenSpot-v2" }),
    h("h1", { class: "page-title", text: "Benchmark" }),
    h("p", { class: "sub", text: "All items with the saved answer of each model. Pick an item to see where each one clicked." }))));

  if (!items.length || !items.some((i) => i.base)) {
    root.append(emptyState("No predictions saved yet", "Prepare the data, then run the evaluation.",
      ["uv run python -m screenagent.prepare_data", "uv run python -m screenagent.evaluate --tag base"]));
    return;
  }
  const hasTuned = items.some((i) => i.tuned);
  const state = { platform: "all", element: "all", outcome: "all", shown: PAGE, sel: null };

  const outcomeOf = (i) => {
    if (!hasTuned) return i.base?.hit ? "right" : "wrong";
    if (!i.base || !i.tuned) return "none";
    if (i.tuned.hit && !i.base.hit) return "fixed";
    if (i.tuned.hit && i.base.hit) return "both";
    if (!i.tuned.hit && i.base.hit) return "broke";
    return "wrong";
  };
  items.forEach((i) => { i.outcome = outcomeOf(i); });
  const count = (f) => items.filter(f).length;
  const outcomes = hasTuned
    ? [["all", "All"], ["fixed", "Fixed by training"], ["wrong", "Still wrong"], ["both", "Both right"], ["broke", "Got worse"]]
    : [["all", "All"], ["right", "Right"], ["wrong", "Wrong"]];

  const countEl = h("span", { class: "count" });
  const tiles = h("div", { class: "tiles", role: "listbox", "aria-label": "Benchmark items" });
  const more = h("button", { class: "btn more", type: "button", text: "Show more", onclick: () => { state.shown += PAGE; paint(); } });
  const inspector = h("aside", { class: "card inspector", "aria-live": "polite" });

  root.append(h("div", { class: "toolbar" },
    segmented([["all", "All"], ["web", "Web"], ["desktop", "Desktop"], ["mobile", "Mobile"]].map(([value, label]) =>
      ({ value, label, count: count((i) => value === "all" || i.platform === value) })), "all", (v) => set("platform", v), "Platform"),
    segmented([["all", "Any target"], ["text", "Text"], ["icon", "Icon"]].map(([value, label]) => ({ value, label })), "all", (v) => set("element", v), "Target kind"),
    segmented(outcomes.map(([value, label]) => ({ value, label, count: count((i) => value === "all" || i.outcome === value) })), "all", (v) => set("outcome", v), "Outcome"),
    countEl),
    h("div", { class: "bench" }, h("div", {}, tiles, more), inspector));

  let list = [];
  function set(key, v) { state[key] = v; state.shown = PAGE; paint(true); }

  function paint(reselect) {
    list = items.filter((i) => (state.platform === "all" || i.platform === state.platform)
      && (state.element === "all" || i.element === state.element)
      && (state.outcome === "all" || i.outcome === state.outcome));
    countEl.textContent = `${list.length.toLocaleString("en-US")} of ${items.length.toLocaleString("en-US")} items`;
    tiles.replaceChildren(...list.slice(0, state.shown).map(tile));
    more.hidden = state.shown >= list.length;
    if (!list.length) tiles.append(h("p", { class: "sub", text: "No items match these filters." }));
    if (reselect || state.sel == null || !list.some((i) => i.n === state.sel)) select(list[0]?.n, false);
  }

  function tile(i) {
    return h("button", { class: "tile", type: "button", role: "option", "data-n": i.n, "aria-selected": String(i.n === state.sel),
      "aria-label": `Item ${i.n}: ${i.instruction}`, onclick: () => select(i.n, false) },
      h("img", { src: benchImg(i.img, 360), alt: "", loading: "lazy" }),
      h("span", { class: "pips" },
        i.base ? h("i", { class: `pip ${i.base.hit ? "hit" : "miss"}`, title: `Base: ${i.base.hit ? "right" : "wrong"}` }) : null,
        i.tuned ? h("i", { class: `pip t ${i.tuned.hit ? "hit" : "miss"}`, title: `Fine-tuned: ${i.tuned.hit ? "right" : "wrong"}` }) : null),
      h("span", { class: "cap", text: i.instruction }));
  }

  function select(n, scroll) {
    state.sel = n;
    tiles.querySelectorAll(".tile").forEach((t) => t.setAttribute("aria-selected", String(Number(t.dataset.n) === n)));
    const i = items.find((x) => x.n === n);
    if (!i) { inspector.replaceChildren(h("p", { class: "sub", text: "Select an item." })); return; }
    if (scroll) tiles.querySelector(`[data-n="${n}"]`)?.scrollIntoView({ block: "nearest" });
    const pos = list.findIndex((x) => x.n === n);
    inspector.replaceChildren(
      h("div", { class: "nav-row" }, h("span", { class: "mono", text: `#${i.n} · ${pos + 1} of ${list.length}` }),
        h("span", {}, h("span", { class: "kbd", text: "←" }), " ", h("span", { class: "kbd", text: "→" }), " to move")),
      stage({ src: benchImg(i.img, 1200), w: i.w, h: i.h, bbox: i.bbox, base: i.base, tuned: i.tuned }),
      h("p", { class: "instr", text: `“${i.instruction}”` }),
      h("div", { class: "verdicts" }, verdict("Base model", i.base, ""), hasTuned ? verdict("Fine-tuned", i.tuned, "t") : null),
      h("dl", { class: "kv" },
        h("dt", { text: "Platform" }), h("dd", { text: `${i.platform} (${i.source})` }),
        h("dt", { text: "Target kind" }), h("dd", { text: i.element }),
        h("dt", { text: "Target box" }), h("dd", { text: i.bbox.map((v) => v.toFixed(3)).join(", ") }),
        h("dt", { text: "Screenshot" }), h("dd", { text: `${i.w} × ${i.h}` })),
      h("a", { class: "btn", href: benchImg(i.img), target: "_blank", rel: "noopener", text: STATIC ? "Open screenshot" : "Open full screenshot" }));
  }

  function verdict(who, p, cls) {
    if (!p) return h("div", { class: "verdict" }, h("div", { class: "who", text: who }), h("div", { class: "what", text: "Not run" }));
    return h("div", { class: `verdict ${cls} ${p.hit ? "hit" : "miss"}` }, h("div", { class: "who", text: who }),
      h("div", { class: "what", text: p.hit ? "Inside the target" : p.x == null ? "No valid answer" : "Missed" }),
      h("div", { class: "raw", text: p.raw || "(empty answer)" }));
  }

  function onKey(e) {
    if (e.target.closest("input, textarea")) return;
    const step = { ArrowRight: 1, ArrowDown: 1, j: 1, ArrowLeft: -1, ArrowUp: -1, k: -1 }[e.key];
    if (!step || !list.length) return;
    e.preventDefault();
    const pos = Math.min(list.length - 1, Math.max(0, list.findIndex((x) => x.n === state.sel) + step));
    if (pos >= state.shown) { state.shown += PAGE; paint(); }
    select(list[pos].n, true);
  }
  addEventListener("keydown", onKey);
  paint(true);
  if (param && items.some((i) => i.n === Number(param))) select(Number(param), true);
  return () => removeEventListener("keydown", onKey);
}
