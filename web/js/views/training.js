// Training: what was trained, on what, for how long. Charts are drawn from the run's log files.
import { h, s, fmt, getJSON, emptyState } from "../dom.js";

export default async function (root) {
  const d = await getJSON("/api/training");
  root.append(h("div", { class: "page-head" }, h("div", {},
    h("p", { class: "eyebrow", text: "LoRA fine-tuning" }),
    h("h1", { class: "page-title", text: "Training" }),
    h("p", { class: "sub", text: d.run?.live ? "The run in progress, read live from its own log files." : "The run that produced the fine-tuned result, read from its own log files." }))));
  if (!d.run) {
    root.append(emptyState("No training run recorded yet", "After a run finishes and is evaluated, it is registered in results/training.json and shown here.",
      ["bash scripts/pipeline.sh first 1024 --scope all --epochs 2"]));
    return;
  }
  const { run, log, evals, config, done, data } = d;
  if (run.live) {
    root.append(liveBanner(run, log, evals));
    // Refresh while this page is open; stops when the user navigates away.
    const timer = setInterval(() => {
      if (!root.isConnected) return clearInterval(timer);
      clearInterval(timer);
      root.replaceChildren();
      (async () => { await (await import("./training.js")).default(root); })();
    }, 20000);
  }
  const last = log.at(-1) ?? {};
  const facts = run.live ? [
    ["Base model", run.model_repo?.split("/").pop()],
    ["LoRA rank", config?.rank], ["Learning rate", config?.lr], ["Image size", run.image_edge ? `${run.image_edge}px` : "–"],
    ["Weight updates", `${fmt.int(last.update ?? 0)} of ${fmt.int(run.total_updates)}`],
    ["Screenshots seen", fmt.int(last.screenshots)],
    ["Training time", last.hours != null ? `${last.hours.toFixed(2)} h` : "–"],
    ["Peak GPU memory", last.peak_vram_mb ? `${(last.peak_vram_mb / 1024).toFixed(2)} GB` : "–"],
  ] : [
    ["Base model", run.model_repo?.split("/").pop() ?? config?.model],
    ["Trainable parameters", done?.trainable_params ? `${(done.trainable_params / 1e6).toFixed(1)} M` : "–"],
    ["LoRA rank", config?.rank], ["Learning rate", config?.lr], ["Image size", run.image_edge ? `${run.image_edge}px` : "–"],
    ["Weight updates", fmt.int(done?.updates)], ["Screenshots seen", fmt.int(done?.screenshots_seen)],
    ["Time", done?.hours != null ? `${done.hours.toFixed(2)} h` : "–"],
    ["Peak GPU memory", done?.peak_vram_mb ? `${(done.peak_vram_mb / 1024).toFixed(2)} GB` : "–"],
    ["GPU", run.gpu ?? "–"],
  ];
  root.append(h("dl", { class: "facts", style: { marginTop: "0" } }, facts.map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: v ?? "–" })))));

  root.append(h("div", { class: "section two" },
    h("div", { class: "card chart" }, h("h2", { class: "h2", text: "Training loss" }),
      h("p", { class: "sub", text: "Lower means the model's answers are closer to the correct coordinates. Counted on the answers only." }),
      lineChart(log.map((r) => [r.update, r.loss]), { xLabel: "weight updates" })),
    h("div", { class: "card chart" }, h("h2", { class: "h2", text: "Held-out check" }),
      h("p", { class: "sub", text: "Share of validation clicks within 0.05 of the correct point. Used to choose the checkpoint; the benchmark was not used for this." }),
      lineChart(evals.map((r) => [r.update, 100 * r["within_0.05"]]), { accent: true, points: true, xLabel: "weight updates", unit: "%" }))));

  if (data) {
    const subsets = Object.entries(data).filter(([k]) => k.startsWith("kept_")).map(([k, v]) => [k.slice(5), v]).sort((a, b) => b[1] - a[1]);
    const total = subsets.reduce((a, [, v]) => a + v, 0);
    root.append(h("section", { class: "section" }, h("div", { class: "section-head" }, h("div", {},
      h("h2", { class: "h2", text: "Training data" }),
      h("p", { class: "sub", text: `${fmt.int(data.train_screenshots)} screenshots with ${fmt.int(data.train_click_targets)} click targets, from the Aguvis stage-1 collection. ${fmt.int(data.val_screenshots)} more were held out for checkpoint choice.` }))),
      h("div", { class: "card" }, h("table", { class: "grid-table" },
        h("thead", {}, h("tr", {}, h("th", { text: "Source" }), h("th", { class: "n", text: "Screenshots" }), h("th", {}))),
        h("tbody", {}, subsets.map(([k, v]) => h("tr", {}, h("td", { class: "mono", text: k }), h("td", { class: "n", text: fmt.int(v) }),
          h("td", {}, h("div", { class: "bar" }, h("i", { class: "b", style: { width: `${100 * v / total}%` } }))))))))));
  }
}

function liveBanner(run, log, evals) {
  const last = log.at(-1) ?? { update: 0, hours: 0 };
  const pct = Math.min(100, 100 * last.update / run.total_updates);
  const rate = last.hours > 0 ? last.update / last.hours : 0;  // updates per hour of GPU time
  const left = rate ? (run.total_updates - last.update) / rate : null;
  const ago = Math.max(0, Math.round(Date.now() / 1000 - run.updated));
  const status = ago < 180 ? "Training now" : "Paused (the GPU is shared with other jobs)";
  const best = evals.length ? Math.max(...evals.map((e) => e["within_0.05"])) : null;
  return h("div", { class: "card live" },
    h("div", { class: "live-head" },
      h("span", { class: `live-dot ${ago < 180 ? "on" : ""}` }),
      h("strong", { text: `${status} · run "${run.run}"` }),
      h("span", { class: "sub", text: `last log ${ago < 60 ? `${ago}s` : `${Math.round(ago / 60)} min`} ago · refreshes every 20 s` })),
    h("div", { class: "progress" }, h("i", { style: { width: `${pct}%` } })),
    h("dl", { class: "facts live-facts" }, [
      ["Progress", `${pct.toFixed(1)}%`],
      ["Latest loss", last.loss != null ? last.loss.toFixed(3) : "–"],
      ["Best held-out check", best != null ? `${(100 * best).toFixed(1)}%` : "–"],
      ["GPU time left", left != null ? `about ${left.toFixed(1)} h` : "–"],
    ].map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: v })))));
}

function lineChart(points, { accent = false, points: dots = false, xLabel = "", unit = "" } = {}) {
  if (points.length < 2) return h("p", { class: "sub", text: "Not enough logged points yet." });
  const W = 640, H = 260, L = 44, R = 12, T = 14, B = 30;
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
  const pad = (yMax - yMin || 1) * 0.08, y0 = Math.max(0, yMin - pad), y1 = yMax + pad;
  const px = (x) => L + (W - L - R) * (x - x0) / (x1 - x0 || 1), py = (y) => T + (H - T - B) * (1 - (y - y0) / (y1 - y0));
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Line chart, ${points.length} points, from ${ys[0].toFixed(2)} to ${ys.at(-1).toFixed(2)}${unit}` });
  for (let i = 0; i <= 4; i++) {
    const v = y0 + (y1 - y0) * i / 4, y = py(v);
    svg.append(s("line", { class: "axis", x1: L, x2: W - R, y1: y, y2: y }),
      s("text", { class: "tick", x: L - 8, y: y + 3, "text-anchor": "end" }, v.toFixed(y1 - y0 >= 20 ? 0 : y1 - y0 >= 2 ? 1 : 2)));
  }
  for (let i = 0; i <= 4; i++) {
    const v = x0 + (x1 - x0) * i / 4;
    svg.append(s("text", { class: "tick", x: px(v), y: H - 10, "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle" },
      Math.round(v).toLocaleString("en-US") + (i === 4 ? ` ${xLabel}` : "")));
  }
  svg.append(s("path", { class: `line ${accent ? "accent" : ""}`, d: points.map((p, i) => `${i ? "L" : "M"}${px(p[0]).toFixed(1)} ${py(p[1]).toFixed(1)}`).join("") }));
  if (dots) points.forEach((p) => svg.append(s("circle", { class: "pt", cx: px(p[0]), cy: py(p[1]), r: 3 })));
  return svg;
}
