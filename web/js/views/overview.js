// Overview: the headline result, a replay of real benchmark items, and the breakdown.
import { h, fmt, getJSON, emptyState, benchImg } from "../dom.js";
import { stage } from "../stage.js";

const ROWS = [["web", "Web"], ["desktop", "Desktop"], ["mobile", "Mobile"], ["text", "Text targets"], ["icon", "Icon targets"]];

export default async function (root) {
  const [sum, bench] = await Promise.all([getJSON("/api/summary"), getJSON("/api/benchmark")]);
  const { base, tuned } = sum;

  if (!base) {
    root.append(
      h("p", { class: "eyebrow", text: "GUI grounding · ScreenSpot-v2" }),
      h("h1", { class: "title", text: "No results measured yet." }),
      h("p", { class: "lede", text: "This page only shows numbers that were produced by running the evaluation. Run the base model first." }),
      h("div", { class: "section" }, emptyState("Measure the base model",
        "Scores the untouched model on all 1,272 benchmark items and saves every click.",
        ["uv run python -m screenagent.evaluate --tag base"])));
    return;
  }

  const b = base.accuracy.overall, t = tuned?.accuracy.overall;
  const params = base.model.includes("500M") ? "500M" : base.model.includes("2.2B") ? "2.2B" : "small";

  const left = h("div", {},
    h("p", { class: "eyebrow", text: `GUI grounding · ScreenSpot-v2 · ${b.n.toLocaleString("en-US")} tasks` }),
    h("h1", { class: "title" }, `A ${params} model `, t ? h("em", { text: "learns where to click." }) : "that cannot click yet."),
    h("p", { class: "lede", text: t
      ? "It is shown a screenshot and an instruction, and answers with one point. The answer counts only if the point lands inside the right element. Same model, same prompt, before and after fine-tuning."
      : "It is shown a screenshot and an instruction, and answers with one point. This is the untouched model. The fine-tuned result will appear here once it is measured." }),
    h("div", { class: "score" },
      h("div", {}, h("div", { class: "cap", text: "Base model" }), h("div", { class: "big" }, fmt.pct(b.accuracy), h("small", { text: "%" }))),
      t ? h("div", { class: "arrow", text: "→" }) : null,
      t ? h("div", { class: "tuned" }, h("div", { class: "cap", text: "Fine-tuned" }), h("div", { class: "big" }, fmt.pct(t.accuracy), h("small", { text: "%" }))) : null),
    facts(sum));

  const right = h("div", {});
  root.append(h("div", { class: "hero" }, left, right));
  const stop = replay(right, bench.items, !!tuned);

  root.append(h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {},
      h("h2", { class: "h2", text: "Where it works and where it does not" }),
      h("p", { class: "sub", text: "Accuracy by platform and by kind of target. Icons are harder than text because there are no words to read." })),
      h("a", { class: "btn", href: "#/benchmark", text: "Open all items" })),
    h("div", { class: "card" }, breakdown(base, tuned))));

  root.append(h("section", { class: "section" },
    h("div", { class: "section-head" }, h("div", {},
      h("h2", { class: "h2", text: "What these numbers mean" }),
      h("p", { class: "sub", text: "Read this before quoting the result." }))),
    h("div", { class: "notes" },
      note("One click, one chance", "Each item is scored on a single answer with no retries. A click one pixel outside the target box is a miss, and so is an answer that is not a click."),
      note("Why the base model scores what it does", `The untouched model wrote a valid click(x, y) answer for ${fmt.pct(base.parse_rate)}% of items` +
        (tuned ? `, the fine-tuned model for ${fmt.pct(tuned.parse_rate)}%.` : ".") +
        ` Format alone is not enough: a valid click at a random point lands inside the target box ${fmt.pct(randomHit(bench.items))}% of the time, because target boxes are small.`),
      note("The benchmark was never trained on", "Training screenshots come from a different dataset. Checkpoints were chosen on held-out training-style screenshots, and the benchmark was run once at the end."),
      note("Adapters, not a new model", "Only small LoRA matrices were trained. The original weights are unchanged, so the before and after differ by the adapter alone."),
      note("Not state of the art", "Larger research models score much higher on this benchmark. The point here is the measured gain from a small model on a 6 GB laptop GPU."))));
  return stop;
}

// Expected accuracy of a uniformly random click = average share of the screen the target box covers.
function randomHit(items) {
  const areas = items.map(({ bbox: [x1, y1, x2, y2] }) => (x2 - x1) * (y2 - y1));
  return 100 * areas.reduce((a, v) => a + v, 0) / Math.max(1, areas.length);
}

function facts(sum) {
  const { base, tuned, training } = sum;
  const rows = [["Benchmark items", fmt.int(base.n_items)], ["Image size", `${base.image_edge}px`]];
  if (training?.hours != null) rows.push(["Training time", `${training.hours.toFixed(1)} h`]);
  if (training?.peak_vram_mb) rows.push(["Peak GPU memory", `${(training.peak_vram_mb / 1024).toFixed(1)} GB`]);
  if (training?.screenshots_seen) rows.push(["Screenshots seen", fmt.int(training.screenshots_seen)]);
  rows.push(["Median answer time", `${fmt.int((tuned || base).median_ms)} ms`]);
  return h("dl", { class: "facts" }, rows.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: v }))));
}

function breakdown(base, tuned) {
  const head = h("tr", {}, h("th", { text: "Group" }), h("th", { class: "n", text: "Items" }),
    h("th", { class: "n", text: "Base" }), tuned ? h("th", { class: "n", text: "Fine-tuned" }) : null,
    tuned ? h("th", { class: "n", text: "Change" }) : null, h("th", {}));
  const body = ROWS.filter(([k]) => base.accuracy[k]).map(([k, label]) => {
    const b = base.accuracy[k], t = tuned?.accuracy[k];
    return h("tr", {}, h("td", { text: label }), h("td", { class: "n", text: fmt.int(b.n) }),
      h("td", { class: "n", text: `${fmt.pct(b.accuracy)}%` }),
      t ? h("td", { class: "n", style: { color: "var(--accent)" }, text: `${fmt.pct(t.accuracy)}%` }) : null,
      t ? h("td", { class: "n", text: `${t.accuracy >= b.accuracy ? "+" : ""}${(t.accuracy - b.accuracy).toFixed(1)}` }) : null,
      h("td", {}, h("div", { class: "bar", role: "img", "aria-label": `${label}: base ${b.accuracy}%${t ? `, fine-tuned ${t.accuracy}%` : ""}` },
        t ? h("i", { class: "t", style: { width: `${t.accuracy}%` } }) : null,
        h("i", { class: "b", style: { width: `${b.accuracy}%` } }))));
  });
  return h("table", { class: "grid-table" }, h("thead", {}, head), h("tbody", {}, body));
}

const note = (title, text) => h("div", { class: "card note" }, h("h3", { text: title }), h("p", { text }));

// Cycles through real benchmark items. With a fine-tuned model, it shows items the
// base model missed and the fine-tuned model got right; the caption says so.
function replay(root, items, hasTuned) {
  const pool = (hasTuned ? items.filter((i) => i.tuned?.hit && i.base && !i.base.hit) : items.filter((i) => i.base))
    .filter((i) => i.w >= i.h);
  if (!pool.length) { root.append(emptyState("Nothing to replay yet", "Predictions will appear here after evaluation.")); return null; }
  for (let i = pool.length - 1; i > 0; i--) { const j = (i * 7919 + 13) % (i + 1); [pool[i], pool[j]] = [pool[j], pool[i]]; }

  const holder = h("div", {});
  const line = h("div", { class: "prompt-line caret" });
  const counter = h("span", { class: "mono", style: { fontSize: "12px", color: "var(--muted)" } });
  let k = 0, timer = null, typer = null, paused = false;
  const pause = h("button", { class: "btn btn-ghost", type: "button", "aria-label": "Pause replay", text: "Pause",
    onclick: () => { paused = !paused; pause.textContent = paused ? "Play" : "Pause"; if (!paused) show(); else clearTimeout(timer); } });
  const next = h("button", { class: "btn btn-ghost", type: "button", text: "Next", onclick: () => { k++; show(); } });
  root.append(holder, h("div", { class: "replay-bar" }, line, counter, pause, next),
    h("p", { class: "sub", text: hasTuned
      ? "Replay of real benchmark items that the base model missed and the fine-tuned model got right. Failures are in the Benchmark tab."
      : "Replay of real benchmark items with the base model's answer." }));

  function show() {
    clearTimeout(timer); clearInterval(typer);
    const it = pool[k % pool.length];
    counter.textContent = `#${it.n}`;
    holder.replaceChildren(stage({ src: benchImg(it.img, 1200), w: it.w, h: it.h, bbox: it.bbox,
      base: it.base, tuned: hasTuned ? it.tuned : null, delay: 0.9, live: true }));
    let c = 0;
    line.textContent = "";
    typer = setInterval(() => { line.textContent = it.instruction.slice(0, ++c); if (c >= it.instruction.length) clearInterval(typer); }, 22);
    if (!paused) timer = setTimeout(() => { k++; show(); }, 5200);
  }
  show();
  return () => { clearTimeout(timer); clearInterval(typer); };
}
