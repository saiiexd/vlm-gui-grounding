// Tiny helpers for building DOM and SVG without a framework.

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  append(el, children);
  return el;
}

export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null && v !== false) el.setAttribute(k, v);
  append(el, children);
  return el;
}

function setAttrs(el, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
}

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
}

export const fmt = {
  pct: (v) => (v == null ? "–" : v.toFixed(1)),
  int: (v) => (v == null ? "–" : Math.round(v).toLocaleString("en-US")),
  xy: (p) => (p && p.x != null ? `${p.x.toFixed(3)}, ${p.y.toFixed(3)}` : "no click parsed"),
};

// The static copy of the interface (GitHub Pages) has no server behind it. It reads the
// same answers from files written by scripts/export_static.py: /api/agent/tasks ->
// data/agent_tasks.json. Benchmark screenshots are pre-made in two sizes.
export const STATIC = document.documentElement.dataset.mode === "static";

export function benchImg(id, w) {
  if (STATIC) return `img/${w && w <= 400 ? "s" : "l"}/${id}.webp`;
  return `/img/bench/${id}${w ? `?w=${w}` : ""}`;
}

export async function getJSON(url) {
  if (STATIC) url = `data/${url.replace("/api/", "").replaceAll("/", "_")}.json`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
}

// Segmented control. options: [{value, label, count}]
export function segmented(options, value, onChange, label) {
  const root = h("div", { class: "seg", role: "group", "aria-label": label });
  const paint = () => [...root.children].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === value)));
  for (const o of options) {
    root.append(h("button", { type: "button", "data-v": o.value, onclick: () => { value = o.value; paint(); onChange(value); } },
      o.label, o.count != null ? h("span", { class: "c", text: o.count.toLocaleString("en-US") }) : null));
  }
  paint();
  return root;
}

export function emptyState(title, body, cmds = []) {
  return h("div", { class: "empty" }, h("b", { text: title }), h("span", { text: body }),
    cmds.map((c) => h("code", { text: c })));
}
