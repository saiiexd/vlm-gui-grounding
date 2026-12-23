// The stage: a screenshot with the target box and each model's click drawn on top.
// Coordinates everywhere are fractions (0-1) of the image width and height.
import { h, s } from "./dom.js";

export function stage({ src, w, h: ih, bbox, base, tuned, note, delay = 0, live = false }) {
  const svg = s("svg", { viewBox: `0 0 ${w} ${ih}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const unit = Math.max(w, ih) * 0.011;  // marker size follows the image, not the page

  if (bbox) {
    const [x1, y1, x2, y2] = bbox;
    svg.append(s("rect", { class: "box", x: x1 * w, y: y1 * ih, width: (x2 - x1) * w, height: (y2 - y1) * ih, rx: unit * 0.3 }));
  }
  if (base && base.x != null) svg.append(baseMark(base, w, ih, unit, delay));
  if (tuned && tuned.x != null) svg.append(tunedMark(tuned, w, ih, unit, delay + (base ? 0.35 : 0), live));

  const img = h("img", { src, alt: "", width: w, height: ih, decoding: "async" });
  const root = h("figure", { class: "stage", style: { aspectRatio: `${w} / ${ih}` } }, img, svg);
  if (note) root.append(h("figcaption", { class: "stage-note", text: note }));
  return root;
}

function baseMark(p, w, ih, u, delay) {
  const cx = p.x * w, cy = p.y * ih, k = u * 0.5;
  const g = s("g", { class: `mark m-base ${p.hit === false ? "miss" : ""}`, style: `animation-delay:${delay}s` });
  g.append(s("circle", { cx, cy, r: u }),
    s("path", { d: `M${cx - k} ${cy - k}L${cx + k} ${cy + k}M${cx + k} ${cy - k}L${cx - k} ${cy + k}` }));
  return g;
}

function tunedMark(p, w, ih, u, delay, live) {
  const cx = p.x * w, cy = p.y * ih;
  const g = s("g", { class: `mark m-tuned ${p.hit === false ? "miss" : ""}`, style: `animation-delay:${delay}s` });
  if (live) g.append(s("circle", { class: "halo pulse", cx, cy, r: u * 1.2 }));
  g.append(s("circle", { class: "halo", cx, cy, r: u * 1.7 }),
    s("path", { d: `M${cx - u * 2.6} ${cy}H${cx - u * 1.1}M${cx + u * 1.1} ${cy}H${cx + u * 2.6}M${cx} ${cy - u * 2.6}V${cy - u * 1.1}M${cx} ${cy + u * 1.1}V${cy + u * 2.6}` }),
    s("circle", { class: "dot", cx, cy, r: u * 0.6 }));
  return g;
}
