// Playground: give the model any screenshot and an instruction, see where it clicks.
import { h, fmt, getJSON, emptyState, benchImg, STATIC } from "../dom.js";
import { stage } from "../stage.js";
import { refreshModelChip } from "../app.js";

export default async function (root) {
  const { items } = await getJSON("/api/benchmark").catch(() => ({ items: [] }));
  if (STATIC) return recorded(root, items);
  let file = null, url = null, dims = null;

  const input = h("input", { type: "file", accept: "image/*", hidden: true, onchange: (e) => take(e.target.files[0]) });
  const instruction = h("input", { class: "field", id: "pg-instr", placeholder: "e.g. open the settings menu", autocomplete: "off",
    onkeydown: (e) => { if (e.key === "Enter") run(); } });
  const go = h("button", { class: "btn btn-primary", type: "button", text: "Find the click", onclick: run });
  const status = h("p", { class: "sub", role: "status" });
  const readout = h("div", { class: "readout" });
  const canvas = h("div", {});
  const drop = h("div", { class: "drop", tabindex: "0", role: "button", "aria-label": "Choose a screenshot",
    onclick: () => input.click(), onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") input.click(); } },
    h("div", {}, h("b", { text: "Drop a screenshot here" }), "or click to choose a file. You can also paste one with Ctrl+V."));
  canvas.append(drop);

  // A few benchmark screenshots as one-click samples, so the page is usable with no file at hand.
  const samples = items.filter((i) => i.w > i.h).filter((_, k) => k % 97 === 0).slice(0, 6);

  root.append(h("div", { class: "page-head" }, h("div", {},
    h("p", { class: "eyebrow", text: "Live model" }),
    h("h1", { class: "page-title", text: "Playground" }),
    h("p", { class: "sub", text: "The model runs on this machine. The first request loads it, which takes a few seconds." }))),
    h("div", { class: "split" },
      h("div", { class: "card panel" },
        h("div", {}, h("label", { class: "lab", for: "pg-instr", text: "Instruction" }), instruction),
        go, status, readout,
        samples.length ? h("div", {}, h("span", { class: "lab", text: "Or start from a benchmark screenshot" }),
          h("div", { class: "samples" }, samples.map((it) => h("button", { type: "button", "aria-label": `Use sample: ${it.instruction}`,
            onclick: () => useSample(it) }, h("img", { src: benchImg(it.img, 360), alt: "", loading: "lazy" }))))) : null,
        input),
      canvas));

  async function useSample(it) {
    const blob = await (await fetch(benchImg(it.img))).blob();
    instruction.value = it.instruction;
    take(new File([blob], "sample.png", { type: blob.type }));
  }

  function take(f) {
    if (!f || !f.type.startsWith("image/")) return;
    file = f;
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(f);
    const probe = new Image();
    probe.onload = () => { dims = { w: probe.naturalWidth, h: probe.naturalHeight }; draw({}); };
    probe.src = url;
    readout.replaceChildren();
    status.textContent = "";
  }

  function draw(preds) {
    canvas.replaceChildren(stage({ src: url, w: dims.w, h: dims.h, base: preds.base, tuned: preds.tuned, live: true,
      note: `${dims.w} × ${dims.h}` }));
  }

  async function run() {
    if (!file) { status.textContent = "Choose a screenshot first."; return; }
    if (!instruction.value.trim()) { status.textContent = "Type what the model should click."; instruction.focus(); return; }
    go.disabled = true;
    status.textContent = "Running the model…";
    const body = new FormData();
    body.append("image", file);
    body.append("instruction", instruction.value.trim());
    body.append("which", "both");
    try {
      const r = await fetch("/api/predict", { method: "POST", body });
      if (!r.ok) throw new Error(`server answered ${r.status}`);
      const out = await r.json();
      const p = out.predictions;
      // With no adapter on disk there is only one model, and it is drawn as the base model.
      draw({ base: p.tuned ? p.base : p.base, tuned: p.tuned });
      readout.replaceChildren(card("Base model", p.base), p.tuned ? card("Fine-tuned", p.tuned, true) : null);
      status.textContent = p.tuned ? "" : "No trained adapter found yet, so only the base model answered.";
      refreshModelChip();
    } catch (err) {
      status.textContent = `Could not run the model: ${err.message}`;
    } finally { go.disabled = false; }
  }

  const card = (who, p, t) => h("div", { class: `verdict ${t ? "t hit" : ""}` }, h("div", { class: "who", text: who }),
    h("div", { class: "what mono", text: fmt.xy(p) }), h("div", { class: "raw", text: `${p.raw || "(empty answer)"} · ${p.ms} ms` }));

  const onPaste = (e) => { const f = [...(e.clipboardData?.files || [])][0]; if (f) take(f); };
  const onOver = (e) => { e.preventDefault(); drop.classList.add("over"); };
  const onDrop = (e) => { e.preventDefault(); drop.classList.remove("over"); take(e.dataTransfer.files[0]); };
  addEventListener("paste", onPaste);
  root.addEventListener("dragover", onOver);
  root.addEventListener("drop", onDrop);
  return () => { removeEventListener("paste", onPaste); if (url) URL.revokeObjectURL(url); };
}

// Static copy: no model runs here, so the page shows what each model answered for a few
// benchmark screenshots during the measured run. Every 97th wide item, hits and misses alike.
function recorded(root, items) {
  const samples = items.filter((i) => i.w > i.h && i.base && i.tuned).filter((_, k) => k % 97 === 0).slice(0, 9);
  const instr = h("p", { class: "instr" });
  const readout = h("div", { class: "readout" });
  const canvas = h("div", {});
  const grid = h("div", { class: "samples" }, samples.map((it) => h("button", { type: "button", "aria-pressed": "false",
    "aria-label": `Show item ${it.n}: ${it.instruction}`, onclick: () => show(it) }, h("img", { src: benchImg(it.img, 360), alt: "", loading: "lazy" }))));

  root.append(h("div", { class: "page-head" }, h("div", {},
    h("p", { class: "eyebrow", text: "Recorded answers" }),
    h("h1", { class: "page-title", text: "Playground" }),
    h("p", { class: "sub", text: "No model runs on this site. Pick a screenshot to see what each model answered in the benchmark run. The local app runs the model on any screenshot you give it." }))),
    h("div", { class: "split" },
      h("div", { class: "card panel" },
        h("div", {}, h("span", { class: "lab", text: "Instruction" }), instr),
        readout,
        h("div", {}, h("span", { class: "lab", text: "Benchmark screenshots" }), grid),
        h("a", { class: "btn", href: "#/benchmark", text: "Open all 1,272 items" })),
      canvas));

  const card = (who, p, t) => h("div", { class: `verdict ${t ? "t" : ""} ${p.hit ? "hit" : "miss"}` }, h("div", { class: "who", text: who }),
    h("div", { class: "what", text: p.hit ? "Inside the target" : p.x == null ? "No valid answer" : "Missed" }),
    h("div", { class: "raw", text: `${p.raw || "(empty answer)"} · ${p.ms} ms` }));

  function show(it) {
    [...grid.children].forEach((b, k) => b.setAttribute("aria-pressed", String(samples[k] === it)));
    instr.textContent = `“${it.instruction}”`;
    readout.replaceChildren(card("Base model", it.base), card("Fine-tuned", it.tuned, true));
    canvas.replaceChildren(stage({ src: benchImg(it.img, 1200), w: it.w, h: it.h, bbox: it.bbox, base: it.base, tuned: it.tuned,
      live: true, note: `#${it.n} · ${it.w} × ${it.h}` }));
  }
  if (samples.length) show(samples[0]);
  else root.append(emptyState("No recorded answers", "The benchmark predictions were not exported."));
}
