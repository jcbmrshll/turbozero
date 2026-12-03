// A view (layout.json "view" panel) of how the value head's mean prediction tracks the
// truth on scored positions, bucketed by how tactical a position is: the engine's margin
// between its best and second-best move, in discs. Each bucket shows, at the page's step,
// the true mean z (the sign of the best score) beside the net's mean value v, with their
// standard errors, the value MSE, policy top1 and value-sign agreement; a bucket opened
// shows the same over every step logged.
//
// The run logs a stream (props.stream, default "value_by_margin") with one row per
// evaluation, of sufficient statistics per margin bin, so any buckets can be drawn from
// it without logging again:
//
//   {step,
//    margin: [m0, m1, ...],   // each bin's lowest margin, ascending; a bin holds margins
//                             // from its own up to the next's, the last one every margin
//                             // above it
//    n, sum_v, sum_v2, sum_z, sum_z2, sum_se, sum_se2,  // per bin: positions, and sums of
//                             // v, v², z, z², (v - z)², (v - z)⁴
//    top1,                    // per bin: positions whose policy's first choice is best
//    decided, sign_ok}        // per bin: positions the engine doesn't call a draw, and of
//                             // those, ones where sign(v) = z
//
// Buckets are lowest margins, "0, 3, 7, 13" for 0–2, 3–6, 7–12 and 13+, each optionally
// named, "close:0, 3, clear:7, sharp:13"; the project keeps the last ones typed (a pref).
// Which buckets are open is kept in the page's location, under the stream's name.

import { h } from "./dom.js";

const DEFAULT_BUCKETS = "close:0, 3, clear:7, sharp:13";
const PRESETS = [
  { label: "brainstorm", text: DEFAULT_BUCKETS },
  { label: "by 2", text: "0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20" },
  { label: "by 4", text: "0, 4, 8, 12, 16, 20, 24" },
  { label: "quartiles", quantiles: 4 },
];
const FIELDS = ["n", "sum_v", "sum_v2", "sum_z", "sum_z2", "sum_se", "sum_se2", "top1", "decided", "sign_ok"];
const PREF = "value_by_margin.buckets";
// room at each end of a bucket's bars, for the axis's labels
const BAR_PAD = 18;

// the bundle's stylesheet, once per frame
function styles() {
  if (document.getElementById("tz-style")) return;
  document.head.append(h("link", { id: "tz-style", rel: "stylesheet", href: new URL("./style.css", import.meta.url).href }));
}

// ------------------------------------------------------------------ buckets and stats

// "close:0, 3, clear:7" -> [{lo, name}] ascending, or throws saying what's wrong
export function parseBuckets(text) {
  const out = [];
  for (const raw of text.replace(/\s*:\s*/g, ":").split(/[,\s]+/).filter(Boolean)) {
    const m = raw.match(/^(?:([^:]+):)?(\d+)$/);
    if (!m) throw new Error(`can't read "${raw}": give lowest margins, e.g. 0, 3, 7, 13`);
    out.push({ lo: Number(m[2]), name: m[1]?.trim() || null });
  }
  if (!out.length) throw new Error("give at least one bucket");
  out.sort((a, b) => a.lo - b.lo);
  for (let i = 1; i < out.length; i++) if (out[i].lo === out[i - 1].lo) throw new Error(`${out[i].lo} is given twice`);
  return out.map((b, i) => ({ ...b, hi: out[i + 1]?.lo ?? null }));
}

const bucketsText = (buckets) => buckets.map((b) => (b.name ? `${b.name}:${b.lo}` : `${b.lo}`)).join(", ");
const range = (b) => (b.hi == null ? `${b.lo}+` : b.hi - 1 === b.lo ? `${b.lo}` : `${b.lo}–${b.hi - 1}`);

// edges splitting a row's positions into k buckets of about the same size
function quantileEdges(row, k) {
  const total = row.n.reduce((a, b) => a + b, 0);
  const edges = [row.margin[0]];
  let seen = 0;
  for (let i = 0; i < row.margin.length; i++) {
    if (seen >= (total * edges.length) / k && row.margin[i] > edges.at(-1) && edges.length < k) edges.push(row.margin[i]);
    seen += row.n[i];
  }
  return edges.join(", ");
}

// a row's bins summed into each bucket: [{n, v, z, mse, top1, sign, ...se}] by bucket
function aggregate(row, buckets) {
  const sums = buckets.map(() => Object.fromEntries(FIELDS.map((f) => [f, 0])));
  for (let i = 0; i < row.margin.length; i++) {
    const m = row.margin[i];
    let b = -1;
    for (let j = 0; j < buckets.length; j++) if (m >= buckets[j].lo) b = j;
    if (b < 0) continue;
    for (const f of FIELDS) sums[b][f] += row[f]?.[i] ?? 0;
  }
  return sums.map(stats);
}

// means and their standard errors (positions taken as independent) from a bucket's sums
function stats(s) {
  const n = s.n;
  if (!n) return { n: 0 };
  const mean = (sum, sum2) => {
    const mu = sum / n;
    return [mu, Math.sqrt(Math.max(sum2 / n - mu * mu, 0) / n)];
  };
  const [v, vSe] = mean(s.sum_v, s.sum_v2);
  const [z, zSe] = mean(s.sum_z, s.sum_z2);
  const [mse, mseSe] = mean(s.sum_se, s.sum_se2);
  const p = s.top1 / n;
  const q = s.decided ? s.sign_ok / s.decided : null;
  return {
    n,
    v, vSe,
    z, zSe,
    mse, mseSe,
    top1: p, top1Se: Math.sqrt((p * (1 - p)) / n),
    sign: q, signSe: q == null ? null : Math.sqrt((q * (1 - q)) / s.decided), decided: s.decided,
    // the net's mean is on the other side of zero from the truth's, and further from it
    // than noise would put it (the error of v - z taken as if v and z were independent)
    flipped: Math.sign(v) * Math.sign(z) < 0 && Math.abs(v - z) > 2 * Math.hypot(vSe, zSe),
  };
}

// ------------------------------------------------------------------ formatting

const fmt = (x, d = 3) => (x == null || !Number.isFinite(x) ? "–" : x.toFixed(d));
const signed = (x, d = 3) => (x == null || !Number.isFinite(x) ? "–" : `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(d)}`);
const pct = (x, d = 0) => (x == null || !Number.isFinite(x) ? "–" : `${(100 * x).toFixed(d)}%`);

// a "nice" bound at or above x: 1, 2, 2.5 or 5 times a power of ten
function nice(x) {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  for (const k of [1, 2, 2.5, 5, 10]) if (k * p >= x) return k * p;
  return 10 * p;
}

// round values from lo to hi, about count of them, with the decimals their step needs
function ticks(lo, hi, count = 4) {
  const step = nice((hi - lo) / count);
  const out = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-6; i++) out.push(i === 0 ? 0 : i * step);
  out.decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (String(step / 10 ** Math.floor(Math.log10(step) + 1e-9)).includes(".") ? 1 : 0));
  return out;
}

const path = (pts) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");

// ------------------------------------------------------------------ render

export async function render({ el, data, host }) {
  styles();
  const name = data?.stream || "value_by_margin";
  const title = data?.title || "Value vs. truth by tactical margin";
  let rows = [];
  let next = 0;
  let location = await host.location();
  let bucketText = (await host.getPref(PREF)) || DEFAULT_BUCKETS;
  let buckets = parseBuckets(bucketText);
  let error = null;
  let hoverStep = null;

  const tip = h("div", { class: "vbm-tip" });
  document.body.append(tip);

  async function read() {
    const got = await host.stream(name, { since: next });
    // keep one row per step, the last logged
    const byStep = new Map(rows.map((r) => [r.step, r]));
    for (const r of got.rows) byStep.set(r.step, r);
    rows = [...byStep.values()].sort((a, b) => a.step - b.step);
    next = got.next;
  }

  // the row shown: the last at or before the page's step, or the latest
  function current() {
    if (!rows.length) return null;
    const at = location.step;
    if (at == null) return rows.at(-1);
    let row = null;
    for (const r of rows) if (r.step <= at) row = r;
    return row ?? rows[0];
  }

  const open = () => new Set((location.state?.[name] ?? "").split(",").filter(Boolean).map(Number));
  function toggle(lo) {
    const o = open();
    o.has(lo) ? o.delete(lo) : o.add(lo);
    const text = [...o].sort((a, b) => a - b).join(",");
    host.navigate({ state: { [name]: text || null } });
  }

  async function setBuckets(text) {
    try {
      buckets = parseBuckets(text);
      bucketText = bucketsText(buckets);
      error = null;
      await host.setPref(PREF, bucketText);
    } catch (e) {
      error = e.message;
    }
    draw();
  }

  function draw() {
    const width = el.clientWidth || 720;
    const row = current();
    el.replaceChildren(
      h("div", { class: "vbm" }, header(row), error && h("div", { class: "vbm-error", text: error }), row ? table(row, width) : empty()),
    );
  }

  function header(row) {
    const input = h("input", {
      class: "vbm-edges",
      value: bucketText,
      spellcheck: "false",
      title: "each bucket's lowest margin in discs, optionally named (name:margin); Enter to apply",
      onkeydown: (e) => {
        if (e.key === "Enter") setBuckets(input.value);
        if (e.key === "Escape") {
          input.value = bucketText;
          input.blur();
        }
      },
      onchange: () => setBuckets(input.value),
    });
    const presets = PRESETS.map((p) =>
      h("button", {
        class: "vbm-chip",
        text: p.label,
        disabled: p.quantiles && !row,
        onclick: () => {
          const text = p.quantiles ? quantileEdges(row, p.quantiles) : p.text;
          input.value = text;
          setBuckets(text);
        },
      }),
    );
    const n = row ? row.n.reduce((a, b) => a + b, 0) : 0;
    const where = row ? `step ${row.step}${location.step == null ? " (latest)" : ""} · ${n} positions` : "";
    return h(
      "div",
      { class: "vbm-head" },
      h("div", { class: "vbm-title" }, h("b", { text: title }), h("span", { class: "dim", text: where })),
      h("div", { class: "vbm-controls" }, h("span", { class: "dim", text: "buckets (best − 2nd, discs)" }), input, presets),
    );
  }

  function empty() {
    return h("div", { class: "vbm-empty dim", text: `No "${name}" rows logged yet.` });
  }

  // one line per bucket: truth and net as bars from zero on one shared scale, then the
  // bucket's numbers; an open bucket has its history under it
  function table(row, width) {
    const now = aggregate(row, buckets);
    const o = open();
    // the bars' scale: symmetric about zero, wide enough for every mean and its error
    let reach = 0;
    for (const s of now) if (s.n) reach = Math.max(reach, Math.abs(s.z) + s.zSe, Math.abs(s.v) + s.vSe);
    reach = nice(reach * 1.05);
    const barW = Math.max(160, Math.min(420, width - 520));

    const head = h(
      "div",
      { class: "vbm-row vbm-colhead dim" },
      h("span", { class: "vbm-name", text: "margin" }),
      h("span", { class: "num", text: "n" }),
      barAxis(barW, reach),
      h("span", { class: "num", text: "v − z" }),
      h("span", { class: "num", text: "mse" }),
      h("span", { class: "num", text: "top1" }),
      h("span", { class: "num", text: "sign" }),
      h("span"),
    );
    const lines = buckets.map((b, i) => {
      const s = now[i];
      const isOpen = o.has(b.lo);
      const line = h(
        "div",
        {
          class: `vbm-row vbm-bucket${isOpen ? " open" : ""}${s.flipped ? " flipped" : ""}`,
          onclick: () => toggle(b.lo),
          title: isOpen ? "hide this bucket's history" : "show this bucket over training",
        },
        h("span", { class: "vbm-name" }, h("span", { class: "vbm-caret", text: isOpen ? "▾" : "▸" }), b.name && h("b", { text: b.name }), h("span", { class: b.name ? "dim" : "", text: range(b) })),
        h("span", { class: "num", text: s.n ? `${s.n}` : "0" }),
        s.n ? bars(s, barW, reach) : h("span", { class: "dim", style: `width:${barW}px`, text: "no positions" }),
        h("span", { class: "num" }, s.n ? signed(s.v - s.z, 2) : "–", s.flipped && h("span", { class: "vbm-flag", title: "the net's mean value is on the other side of zero from the truth's, by more than 2 standard errors of the gap", text: " ⇄ flipped" })),
        h("span", { class: "num", title: s.n ? `± ${fmt(s.mseSe)}` : null, text: s.n ? fmt(s.mse) : "–" }),
        h("span", { class: "num", title: s.n ? `± ${pct(s.top1Se, 1)}` : null, text: s.n ? pct(s.top1) : "–" }),
        h("span", { class: "num", title: s.sign != null ? `± ${pct(s.signSe, 1)}, of ${s.decided} not drawn` : null, text: s.n ? pct(s.sign) : "–" }),
        h("span"),
      );
      return [line, isOpen && history(b, width)];
    });
    return h(
      "div",
      { class: "vbm-table" },
      legend(),
      head,
      lines,
      h("div", { class: "vbm-foot dim", text: "z = sign of the engine's best score · v = the net's value · bars ± 1 s.e. (positions taken as independent) · click a bucket for its history" }),
    );
  }

  function legend() {
    return h(
      "div",
      { class: "vbm-legend" },
      h("span", { class: "vbm-key z" }),
      h("span", { text: "truth, mean z" }),
      h("span", { class: "vbm-key v" }),
      h("span", { text: "net, mean v" }),
    );
  }

  // where a mean goes on a bucket's bars, w wide, out to ± reach; room left at the ends
  // for the axis's labels
  const barX = (w, reach) => (t) => w / 2 + (t / reach) * (w / 2 - BAR_PAD);

  function barAxis(w, reach) {
    const x = barX(w, reach);
    const ts = ticks(-reach, reach, 4);
    return h(
      "svg",
      { class: "vbm-axis", width: w, height: 16 },
      ts.map((t) => h("text", { x: x(t), y: 11, "text-anchor": "middle", text: t === 0 ? "0" : signed(t, ts.decimals) })),
    );
  }

  // truth over net, from zero, each with its error whisker
  function bars(s, w, reach) {
    const x = barX(w, reach);
    const H = 30;
    const bar = (mu, se, y, cls) => {
      const x0 = Math.min(x(0), x(mu));
      const bw = Math.max(Math.abs(x(mu) - x(0)), 1);
      return h(
        "g",
        { class: cls },
        h("rect", { x: x0, y, width: bw, height: 9, rx: 2 }),
        h("path", { class: "whisker", d: `M${x(mu - se)},${y + 4.5}H${x(mu + se)}M${x(mu - se)},${y + 1.5}v6M${x(mu + se)},${y + 1.5}v6` }),
      );
    };
    const g = h(
      "svg",
      { class: "vbm-bars", width: w, height: H },
      ticks(-reach, reach, 4).map((t) => h("path", { class: t === 0 ? "zero" : "grid", d: `M${x(t)},0V${H}` })),
      bar(s.z, s.zSe, 4, "z"),
      bar(s.v, s.vSe, 17, "v"),
    );
    g.addEventListener("mousemove", (e) =>
      showTip(e, [
        ["truth z", `${signed(s.z)} ± ${fmt(s.zSe)}`],
        ["net v", `${signed(s.v)} ± ${fmt(s.vSe)}`],
        ["v − z", signed(s.v - s.z)],
      ]),
    );
    g.addEventListener("mouseleave", hideTip);
    return g;
  }

  // ---------------------------------------------------------------- a bucket over time

  function history(b, width) {
    const series = rows.map((r) => ({ step: r.step, ...aggregate(r, buckets)[buckets.findIndex((x) => x.lo === b.lo)] })).filter((s) => s.n);
    if (!series.length) return h("div", { class: "vbm-history dim", "data-lo": b.lo, text: "no positions in this bucket at any step" });
    const at = current()?.step;
    const w = Math.max(200, Math.floor((width - 40) / 3) - 12);
    const charts = [
      chart(series, w, at, {
        title: "mean z vs mean v",
        note: series.some((s) => s.flipped) && "shaded: flipped",
        lines: [
          { key: "z", se: "zSe", cls: "z", label: "truth z" },
          { key: "v", se: "vSe", cls: "v", label: "net v" },
        ],
        zero: true,
        marks: "flipped",
        format: (x, d = 3) => signed(x, d),
      }),
      chart(series, w, at, { title: "value mse", lines: [{ key: "mse", se: "mseSe", cls: "one", label: "mse" }], format: (x, d = 3) => fmt(x, d) }),
      chart(series, w, at, {
        title: "top1 · sign agreement",
        lines: [
          { key: "top1", se: "top1Se", cls: "one", label: "top1" },
          { key: "sign", se: "signSe", cls: "two", label: "sign" },
        ],
        domain: [0, 1],
        format: (x, d) => pct(x, d == null ? 1 : Math.max(0, d - 2)),
      }),
    ];
    return h("div", { class: "vbm-history", "data-lo": b.lo, onclick: (e) => e.stopPropagation() }, charts);
  }

  // a small line chart of a bucket's series against step, with ± 1 s.e. bands, the
  // page's step marked, and the steps where `marks` is true shaded; hovering reads every
  // chart at one step, a click goes to it
  function chart(series, w, at, { title, note, lines, zero, domain, marks, format }) {
    const H = 130;
    const pad = { l: 44, r: 8, t: 8, b: 18 };
    const steps = series.map((s) => s.step);
    const x0 = steps[0];
    const x1 = Math.max(steps.at(-1), x0 + 1);
    let [lo, hi] = domain ?? [Infinity, -Infinity];
    if (!domain) {
      for (const s of series)
        for (const l of lines) {
          if (s[l.key] == null) continue;
          lo = Math.min(lo, s[l.key] - (s[l.se] ?? 0));
          hi = Math.max(hi, s[l.key] + (s[l.se] ?? 0));
        }
      if (zero) {
        const r = nice(Math.max(Math.abs(lo), Math.abs(hi)));
        [lo, hi] = [-r, r];
      } else {
        const span = hi - lo || Math.abs(hi) || 1;
        [lo, hi] = [lo - span * 0.08, hi + span * 0.08];
      }
    }
    const X = (s) => pad.l + ((s - x0) / (x1 - x0)) * (w - pad.l - pad.r);
    const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);

    const yt = ticks(lo, hi, 3);
    const svg = h(
      "svg",
      { class: "vbm-chart", width: w, height: H },
      marks &&
        series.map((s, i) => {
          if (!s[marks]) return null;
          // from halfway to the step before to halfway to the step after
          const a = i ? (X(series[i - 1].step) + X(s.step)) / 2 : X(s.step);
          const b = i < series.length - 1 ? (X(s.step) + X(series[i + 1].step)) / 2 : X(s.step);
          return h("rect", { class: "mark", x: a, y: pad.t, width: Math.max(b - a, 2), height: H - pad.t - pad.b });
        }),
      yt.map((t) => [h("path", { class: t === 0 && zero ? "zero" : "grid", d: `M${pad.l},${Y(t)}H${w - pad.r}` }), h("text", { class: "tick", x: pad.l - 5, y: Y(t) + 3, "text-anchor": "end", text: zero && t === 0 ? "0" : format(t, yt.decimals) })]),
      ticks(x0, x1, Math.max(2, Math.floor(w / 90))).map((t) => h("text", { class: "tick", x: X(t), y: H - 4, "text-anchor": "middle", text: `${t}` })),
      lines.map((l) => {
        const pts = series.filter((s) => s[l.key] != null);
        const band = pts.map((s) => [X(s.step), Y(s[l.key] + s[l.se])]).concat(pts.map((s) => [X(s.step), Y(s[l.key] - s[l.se])]).reverse());
        return h("g", { class: l.cls }, h("path", { class: "band", d: path(band) + "Z" }), h("path", { class: "line", d: path(pts.map((s) => [X(s.step), Y(s[l.key])])) }));
      }),
      at != null && h("path", { class: "now", d: `M${X(at)},${pad.t}V${H - pad.b}` }),
      hoverStep != null && h("path", { class: "cross", d: `M${X(hoverStep)},${pad.t}V${H - pad.b}` }),
      hoverStep != null &&
        lines.map((l) => {
          const s = series.find((s) => s.step === hoverStep);
          return s && s[l.key] != null && h("circle", { class: `dot ${l.cls}`, cx: X(s.step), cy: Y(s[l.key]), r: 4 });
        }),
    );
    // the step nearest the pointer
    const nearest = (e) => {
      const r = svg.getBoundingClientRect();
      const s = x0 + ((e.clientX - r.left - pad.l) / (w - pad.l - pad.r)) * (x1 - x0);
      let best = series[0];
      for (const p of series) if (Math.abs(p.step - s) < Math.abs(best.step - s)) best = p;
      return best;
    };
    svg.addEventListener("mousemove", (e) => {
      const p = nearest(e);
      showTip(e, [[`step ${p.step}`, `n ${p.n}`], ...lines.map((l) => [l.label, p[l.key] == null ? "–" : `${format(p[l.key])} ± ${format(p[l.se]).replace(/^[+−]/, "")}`])]);
      if (hoverStep !== p.step) {
        hoverStep = p.step;
        redrawHistories();
      }
    });
    svg.addEventListener("mouseleave", () => {
      hideTip();
      hoverStep = null;
      redrawHistories();
    });
    svg.addEventListener("click", (e) => {
      const p = nearest(e);
      // back to following the latest when the last step is picked
      host.navigate({ step: p.step === rows.at(-1)?.step ? null : p.step, replace: true });
    });
    return h("div", { class: "vbm-chart-box" }, h("div", { class: "vbm-chart-title" }, h("span", { text: title }), lines.length > 1 && lines.map((l) => [h("span", { class: `vbm-key ${l.cls}` }), h("span", { class: "dim", text: l.label })]), note && [h("span", { class: "vbm-key mark" }), h("span", { class: "dim", text: note })]), svg);
  }

  // the histories again, for a new hover step, leaving the rest (and the input) be
  let pending = false;
  function redrawHistories() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      const width = el.clientWidth || 720;
      for (const node of el.querySelectorAll(".vbm-history")) {
        const lo = Number(node.dataset.lo);
        const b = buckets.find((x) => x.lo === lo);
        if (b) node.replaceWith(history(b, width));
      }
    });
  }

  function showTip(e, pairs) {
    tip.replaceChildren(...pairs.map(([k, v]) => h("div", {}, h("span", { class: "dim", text: k }), h("b", { text: v }))));
    tip.style.display = "block";
    const r = tip.getBoundingClientRect();
    const W = document.documentElement.clientWidth;
    let left = e.clientX + 14;
    if (left + r.width > W - 4) left = e.clientX - r.width - 14;
    let top = e.clientY + 12;
    if (top + r.height > document.documentElement.scrollHeight - 4) top = e.clientY - r.height - 10;
    tip.style.left = `${Math.max(4, left)}px`;
    tip.style.top = `${Math.max(4, top)}px`;
  }
  function hideTip() {
    tip.style.display = "none";
  }

  await read();
  draw();
  let lastWidth = el.clientWidth;
  const resize = new ResizeObserver(() => {
    if (el.clientWidth !== lastWidth) {
      lastWidth = el.clientWidth;
      draw();
    }
  });
  resize.observe(el);

  return {
    async update(change) {
      if (change.location) location = change.location;
      if (change.run) await read();
      if (change.location || change.run || change.theme) draw();
    },
    destroy() {
      resize.disconnect();
      tip.remove();
    },
  };
}
