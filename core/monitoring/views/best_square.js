// A view (layout.json "view" panel) of where on the board the network's raw outputs measure
// up to the engine's, on the engine-labelled set: each square shaded by the network's
// top1 and value MSE on the positions whose best move (the engine's) is that square, one
// board for each. The shading is either relative, each square against the same eval's
// figure over every position (better or worse than the net's average there), or absolute,
// on one scale over every eval logged, so that stepping through training shows the board
// fill in. Optionally the board's symmetries are folded, pooling the squares a symmetry
// maps onto each other (the 8 corners, X-squares, ...), for 8 times the positions each.
// Clicking a square shows it over every eval, beside the net's figure over every position;
// shift-click adds squares to compare (up to 4).
//
// The run logs a stream (props.stream, default "best_square") with one row per evaluation,
// of sufficient statistics per square, so the view can pool and shade them as it likes:
//
//   {step,
//    size: [rows, cols],     // the board; square i is row i // cols, column i % cols,
//                            // drawn from the top left (a1 in Othello)
//    n,                      // per square: positions whose best move is the square; a
//                            // position whose best moves tie counts 1/k to each of its k
//    top1,                   // per square: of those, ones where the net's first choice is
//                            // one of the best (as many shares)
//    sum_se, sum_se2}        // per square: sums of (v - z)², (v - z)⁴ over them, z the sign
//                            // of the best score
//
// How it's shaded is kept as a preference; the squares picked, in the page's location under
// the stream's name ("d3,a1"), so a reload or a shared link opens them again.

import { h } from "./dom.js";

const PREF = "best_square.view";
const DEFAULTS = { mode: "relative", fold: false, minN: 20, cell: "value" };
const FIELDS = ["n", "top1", "sum_se", "sum_se2"];
// the squares picked to compare, in order, in series colours that stand out from the
// shading's green (better) and red (worse)
const PICK_COLORS = ["s1", "s4", "s5", "s6"];
const COLUMNS = "abcdefghijklmnopqrstuvwxyz";
// Othello's names for the squares along an edge and next to a corner, by the first square
// of each kind (with the symmetries folded, a kind of square is one set of squares)
const OTHELLO_KINDS = { 0: "corner", 1: "C-square", 2: "A-square", 3: "B-square", 9: "X-square" };

const sgn = (x) => (x >= 0 ? "+" : "−");
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const METRICS = [
  {
    key: "top1",
    title: "top1",
    blurb: "the net's first choice is one of the engine's best",
    better: 1,
    cell: (x, wide) => `${Math.round(100 * x)}${wide ? "%" : ""}`,
    cellDelta: (d) => `${sgn(d)}${Math.round(100 * Math.abs(d))}`,
    full: (x) => pct(x),
    se: (x) => `${(100 * x).toFixed(1)}`,
    delta: (d) => `${sgn(d)}${(100 * Math.abs(d)).toFixed(1)} pts`,
    tick: (x, d) => `${(100 * x).toFixed(Math.max(0, d - 2))}%`,
  },
  {
    key: "mse",
    title: "value mse",
    blurb: "(v − z)², z the sign of the engine's best score",
    better: -1,
    cell: (x) => x.toFixed(2).replace(/^0/, ""),
    cellDelta: (d) => `${sgn(d)}${Math.abs(d).toFixed(2).replace(/^0/, "")}`,
    full: (x) => x.toFixed(3),
    se: (x) => x.toFixed(3),
    delta: (d) => `${sgn(d)}${Math.abs(d).toFixed(3)}`,
    tick: (x, d) => x.toFixed(d),
  },
];

// the bundle's stylesheets, once per frame
function styles() {
  for (const [id, file] of [
    ["tz-style", "./style.css"],
    ["tz-best-square", "./best_square.css"],
  ]) {
    if (!document.getElementById(id)) document.head.append(h("link", { id, rel: "stylesheet", href: new URL(file, import.meta.url).href }));
  }
}

// ------------------------------------------------------------------ the board

// a square's name: its column's letter and its row's number, "a1" the top left
const squareName = (i, cols) => `${COLUMNS[i % cols]}${Math.floor(i / cols) + 1}`;

function squareIndex(name, rows, cols) {
  const m = name.match(/^([a-z])(\d+)$/);
  if (!m) return null;
  const c = COLUMNS.indexOf(m[1]);
  const r = Number(m[2]) - 1;
  return c >= 0 && c < cols && r >= 0 && r < rows ? r * cols + c : null;
}

// each square's set under the board's symmetries, as the set's first square: a square
// board's 8 (turns and reflections), any other's left-right mirror
function symmetryClasses(rows, cols) {
  const out = [];
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const R = rows - 1 - r;
      const C = cols - 1 - c;
      const images =
        rows === cols
          ? [[r, c], [c, r], [r, C], [R, c], [R, C], [c, R], [C, r], [C, R]]
          : [[r, c], [r, C]];
      out.push(Math.min(...images.map(([a, b]) => a * cols + b)));
    }
  return out;
}

// ------------------------------------------------------------------ stats

function stats(s) {
  const n = s.n;
  if (!(n > 0)) return { n: 0 };
  const top1 = Math.min(Math.max(s.top1 / n, 0), 1);
  const mse = s.sum_se / n;
  return {
    n,
    top1,
    top1Se: Math.sqrt((top1 * (1 - top1)) / n),
    mse,
    mseSe: Math.sqrt(Math.max(s.sum_se2 / n - mse * mse, 0) / n),
  };
}

const zero = () => Object.fromEntries(FIELDS.map((f) => [f, 0]));

// a row's squares, each with its own stats or (folded) its symmetry set's, and the stats
// over every position
const memo = new WeakMap();
function board(row, fold) {
  let byFold = memo.get(row);
  if (!byFold) memo.set(row, (byFold = {}));
  if (byFold[fold]) return byFold[fold];
  const [rows, cols] = row.size;
  const N = rows * cols;
  const group = fold ? symmetryClasses(rows, cols) : [...Array(N).keys()];
  const acc = Array.from({ length: N }, zero);
  const total = zero();
  for (let i = 0; i < N; i++)
    for (const f of FIELDS) {
      const x = row[f]?.[i] ?? 0;
      acc[group[i]][f] += x;
      total[f] += x;
    }
  const pooled = acc.map(stats);
  return (byFold[fold] = { rows, cols, group, cells: group.map((g) => pooled[g]), overall: stats(total) });
}

// ------------------------------------------------------------------ scales

function nice(x) {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  for (const k of [1, 2, 2.5, 5, 10]) if (k * p >= x - 1e-12) return k * p;
  return 10 * p;
}

// x rounded up to a round number, a closer one than nice's: a scale's end
function roundUp(x) {
  const p = 10 ** Math.floor(Math.log10(x));
  for (const k of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (k * p >= x - 1e-12) return k * p;
  return 10 * p;
}

// round values from lo to hi, about count of them, with the decimals their step needs
function ticks(lo, hi, count = 4) {
  const step = nice((hi - lo) / count);
  const out = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-6; i++) out.push(i === 0 ? 0 : i * step);
  const mag = Math.floor(Math.log10(step) + 1e-9);
  out.decimals = Math.max(0, -mag + (Number.isInteger(Math.round((step / 10 ** mag) * 1e6) / 1e6) ? 0 : 1));
  return out;
}

const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const ink = (name, share) => `color-mix(in oklab, var(--sg-${name}) ${Math.round(share)}%, var(--sg-well))`;

// ------------------------------------------------------------------ render

export async function render({ el, data, host }) {
  styles();
  const name = data?.stream || "best_square";
  const title = data?.title || "Accuracy by the engine's best square";
  let rows = [];
  let next = 0;
  let location = await host.location();
  const view = { ...DEFAULTS, ...((await host.getPref(PREF)) ?? {}) };
  let hoverStep = null;
  let absCache = null;

  const tip = h("div", { class: "bsq-tip" });
  document.body.append(tip);

  async function read() {
    const got = await host.stream(name, { since: next });
    if (!got.rows.length) return false;
    // one row per step, the last logged
    const byStep = new Map(rows.map((r) => [r.step, r]));
    for (const r of got.rows) if (Array.isArray(r.size)) byStep.set(r.step, r);
    rows = [...byStep.values()].sort((a, b) => a.step - b.step);
    next = got.next;
    absCache = null;
    return true;
  }

  function setView(change) {
    Object.assign(view, change);
    absCache = null;
    host.setPref(PREF, view);
    draw();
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

  // the squares picked, as indices, in the order they were
  function picks(rowsN, cols) {
    const text = location.state?.[name] ?? "";
    const out = [];
    for (const s of text.split(",").filter(Boolean)) {
      const i = squareIndex(s, rowsN, cols);
      if (i != null && !out.includes(i)) out.push(i);
    }
    return out.slice(0, PICK_COLORS.length);
  }

  function pick(i, add, b) {
    const cur = picks(b.rows, b.cols);
    // folded, a square stands for its whole set: picking another of the set is picking it
    const same = (j) => (view.fold ? b.group[j] === b.group[i] : j === i);
    let out;
    if (add) {
      out = cur.some(same) ? cur.filter((j) => !same(j)) : [...cur, i];
      if (out.length > PICK_COLORS.length) out = out.slice(-PICK_COLORS.length);
    } else {
      out = cur.length === 1 && same(cur[0]) ? [] : [i];
    }
    host.navigate({ state: { [name]: out.map((j) => squareName(j, b.cols)).join(",") || null } });
  }

  // each metric's absolute range: over every eval's squares with enough positions, from
  // the 2nd percentile to the 98th, so that a few outliers (a net's first evals, a square
  // with barely enough positions) don't take the scale; beyond it squares shade as its ends
  function absolute() {
    if (absCache) return absCache;
    const out = {};
    for (const m of METRICS) {
      const xs = [];
      for (const r of rows) for (const s of board(r, view.fold).cells) if (s.n >= view.minN) xs.push(s[m.key]);
      xs.sort((a, b) => a - b);
      const q = (p) => xs[Math.min(xs.length - 1, Math.max(0, Math.round(p * (xs.length - 1))))];
      let [lo, hi] = xs.length ? [q(0.02), q(0.98)] : [0, 1];
      if (hi - lo < 1e-6) [lo, hi] = [lo - 0.01, hi + 0.01];
      out[m.key] = { lo, hi };
    }
    return (absCache = out);
  }

  // how far from the eval's own figure a metric's squares reach, for the relative shading
  function reach(b, m) {
    let r = 0;
    for (const s of b.cells) if (s.n >= view.minN) r = Math.max(r, Math.abs(s[m.key] - b.overall[m.key]));
    return roundUp(r || 0.01);
  }

  // a square's fill on metric m's board; null when it has too few positions to shade
  function fill(s, m, b, scale) {
    if (!(s.n >= view.minN)) return null;
    // t from -1 (worst) to 1 (best): around the eval's own figure, or across the scale
    let t;
    if (view.mode === "relative") t = ((s[m.key] - b.overall[m.key]) * m.better) / scale;
    else {
      t = (2 * (s[m.key] - scale.lo)) / (scale.hi - scale.lo) - 1;
      if (m.better < 0) t = -t;
    }
    t = clamp(t, -1, 1);
    return ink(t >= 0 ? "good" : "bad", 92 * Math.abs(t));
  }

  function draw() {
    const width = el.clientWidth || 760;
    const row = current();
    el.replaceChildren(h("div", { class: "bsq" }, header(row), row ? body(row, width) : h("div", { class: "bsq-empty dim", text: `No "${name}" rows logged yet.` })));
  }

  function header(row) {
    const b = row && board(row, view.fold);
    const where = row ? `step ${row.step}${location.step == null ? " (latest)" : ""} · ${Math.round(b.overall.n)} positions` : "";
    const seg = (label, key, value, tip) =>
      h("button", { class: `bsq-seg${view[key] === value ? " on" : ""}`, text: label, title: tip, onclick: () => setView({ [key]: value }) });
    const minN = h("input", {
      class: "bsq-num",
      type: "number",
      min: 0,
      value: view.minN,
      title: "squares with fewer positions than this aren't shaded",
      onchange: () => setView({ minN: Math.max(0, Number(minN.value) || 0) }),
    });
    return h(
      "div",
      { class: "bsq-head" },
      h("div", { class: "bsq-title" }, h("b", { text: title }), h("span", { class: "dim", text: where })),
      h(
        "div",
        { class: "bsq-controls" },
        h(
          "span",
          { class: "bsq-group" },
          h("span", { class: "dim", text: "shade" }),
          seg("relative", "mode", "relative", "each square against this eval's figure over every position"),
          seg("absolute", "mode", "absolute", "on one scale over every eval logged"),
        ),
        h(
          "span",
          { class: "bsq-group" },
          h("span", { class: "dim", text: "show" }),
          seg("value", "cell", "value", "each square's figure"),
          seg("Δ", "cell", "delta", "each square's figure less this eval's over every position"),
          seg("n", "cell", "n", "how many positions each square's figure is over"),
          seg("none", "cell", "none", "the shading alone"),
        ),
        h(
          "label",
          { class: "bsq-group bsq-check", title: "pool the squares the board's symmetries map onto each other (8 corners, 8 X-squares, ...)" },
          h("input", { type: "checkbox", checked: view.fold, onchange: (e) => setView({ fold: e.target.checked }) }),
          h("span", { text: "fold symmetries" }),
        ),
        h("label", { class: "bsq-group" }, h("span", { class: "dim", text: "min n" }), minN),
      ),
    );
  }

  function body(row, width) {
    const b = board(row, view.fold);
    const picked = picks(b.rows, b.cols);
    const side = width >= 2 * 250 + 28;
    const size = Math.floor(Math.min(380, side ? (width - 28) / 2 : width - 4));
    const abs = view.mode === "absolute" ? absolute() : null;
    return [
      h(
        "div",
        { class: "bsq-boards" },
        METRICS.map((m) => {
          const scale = abs ? abs[m.key] : reach(b, m);
          return h(
            "div",
            { class: "bsq-board-box" },
            h("div", { class: "bsq-board-title" }, h("b", { text: m.title }), h("span", { class: "dim", text: `${m.full(b.overall[m.key])} over all` })),
            boardSvg(b, m, scale, size, picked),
            legend(b, m, scale, size),
          );
        }),
      ),
      picked.length ? history(picked, b, width) : h("div", { class: "bsq-hint dim", text: "click a square for its history · shift-click to compare up to 4" }),
      h("div", {
        class: "bsq-foot dim",
        text:
          "A square's positions are those whose best move (the engine's) is played there; tied best moves share a position. " +
          "Errors ± 1 s.e., positions taken as independent (a game's positions aren't quite).",
      }),
    ];
  }

  function boardSvg(b, m, scale, size, picked) {
    const pad = 14;
    const cell = (size - pad) / Math.max(b.rows, b.cols);
    const wide = cell >= 40;
    const X = (c) => pad + c * cell;
    const Y = (r) => pad + r * cell;
    const pickOf = (i) => picked.findIndex((j) => (view.fold ? b.group[j] === b.group[i] : j === i));
    const svg = h(
      "svg",
      { class: "bsq-board", width: pad + b.cols * cell, height: pad + b.rows * cell },
      [...Array(b.cols).keys()].map((c) => h("text", { class: "coord", x: X(c) + cell / 2, y: 10, "text-anchor": "middle", text: COLUMNS[c] })),
      [...Array(b.rows).keys()].map((r) => h("text", { class: "coord", x: 6, y: Y(r) + cell / 2 + 3.5, "text-anchor": "middle", text: `${r + 1}` })),
      b.cells.map((s, i) => {
        const r = Math.floor(i / b.cols);
        const c = i % b.cols;
        const color = fill(s, m, b, scale);
        const label =
          !s.n || view.cell === "none"
            ? ""
            : view.cell === "n"
              ? `${Math.round(s.n)}`
              : view.cell === "delta"
                ? m.cellDelta(s[m.key] - b.overall[m.key])
                : m.cell(s[m.key], wide);
        const k = pickOf(i);
        return h(
          "g",
          {
            class: `sq${color ? "" : " thin"}${s.n ? "" : " empty"}`,
            "data-i": i,
            "data-g": b.group[i],
            onmouseenter: () => hot(b.group[i], i),
            onmouseleave: () => hot(null),
            onmousemove: (e) => showTip(e, tipRows(b, i)),
            onclick: (e) => pick(i, e.shiftKey || e.metaKey || e.ctrlKey, b),
          },
          h("rect", { class: "cell", x: X(c), y: Y(r), width: cell, height: cell, style: color ? `fill:${color}` : null }),
          label && h("text", { class: "val", x: X(c) + cell / 2, y: Y(r) + cell / 2 + 4, "text-anchor": "middle", style: `font-size:${Math.max(8, Math.min(12, cell / 3.8))}px`, text: label }),
          k >= 0 && [
            h("rect", { class: "pick", x: X(c) + 2, y: Y(r) + 2, width: cell - 4, height: cell - 4, style: `stroke:var(--sg-${PICK_COLORS[k]})` }),
            h("rect", { class: "pick-ring", x: X(c) + 4, y: Y(r) + 4, width: cell - 8, height: cell - 8 }),
          ],
        );
      }),
      h("rect", { class: "frame", x: pad, y: pad, width: b.cols * cell, height: b.rows * cell }),
    );
    return svg;
  }

  // the squares hovered on both boards: the one under the pointer, and (folded) its set
  function hot(g, i) {
    for (const node of el.querySelectorAll(".bsq-board .sq")) {
      node.classList.toggle("hot", g != null && Number(node.dataset.i) === i);
      node.classList.toggle("mate", g != null && view.fold && Number(node.dataset.g) === g && Number(node.dataset.i) !== i);
    }
    if (g == null) hideTip();
  }

  function kindName(b, i) {
    const kind = b.rows === 8 && b.cols === 8 ? OTHELLO_KINDS[b.group[i]] : null;
    return kind ?? `${squareName(b.group[i], b.cols)}'s set`;
  }

  function tipRows(b, i) {
    const s = b.cells[i];
    const head = view.fold ? [`${squareName(i, b.cols)}`, `${kindName(b, i)}, ×${b.group.filter((g) => g === b.group[i]).length} pooled`] : [squareName(i, b.cols), ""];
    if (!s.n) return [head, ["no positions", ""]];
    return [
      head,
      ["positions", `${Math.round(s.n)}${s.n < view.minN ? " (too few to shade)" : ""}`],
      ...METRICS.flatMap((m) => [
        [m.title, `${m.full(s[m.key])} ± ${m.se(s[`${m.key}Se`])}`],
        ["  vs over all", m.delta(s[m.key] - b.overall[m.key])],
      ]),
    ];
  }

  // the shading's key, as wide as the board: worse on the left, better on the right
  function legend(b, m, scale, size) {
    let left;
    let right;
    let mid = null;
    let stops;
    if (view.mode === "relative") {
      left = m.delta(-scale * m.better);
      right = m.delta(scale * m.better);
      mid = `${m.full(b.overall[m.key])}`;
      stops = `${ink("bad", 92)}, var(--sg-well) 50%, ${ink("good", 92)}`;
    } else {
      const [worse, better] = m.better > 0 ? [scale.lo, scale.hi] : [scale.hi, scale.lo];
      // the ends hold every square beyond them
      left = `${m.better > 0 ? "≤" : "≥"} ${m.full(worse)}`;
      right = `${m.better > 0 ? "≥" : "≤"} ${m.full(better)}`;
      stops = `${ink("bad", 92)}, var(--sg-well) 50%, ${ink("good", 92)}`;
    }
    return h(
      "div",
      { class: "bsq-legend", style: `width:${size}px; padding-left:14px` },
      h("div", { class: "bsq-ramp", style: `background: linear-gradient(90deg in oklab, ${stops})` }),
      h(
        "div",
        { class: "bsq-ramp-labels" },
        h("span", { text: `worse ${left}` }),
        mid && h("span", { class: "dim", text: `${mid} over all` }),
        h("span", { text: `${right} better` }),
      ),
    );
  }

  // ---------------------------------------------------------------- squares over time

  function history(picked, b, width) {
    const series = picked.map((i, k) => ({
      label: view.fold ? `${squareName(i, b.cols)} (${kindName(b, i)})` : squareName(i, b.cols),
      color: PICK_COLORS[k],
      at: (r) => board(r, view.fold).cells[i],
    }));
    const overall = { label: "over all", color: "dim", dashed: true, at: (r) => board(r, view.fold).overall };
    const all = [...series, overall];
    const at = current()?.step;
    const w = Math.max(240, Math.floor(width >= 560 ? (width - 24) / 2 : width - 4));
    return h(
      "div",
      { class: "bsq-history" },
      h(
        "div",
        { class: "bsq-keys" },
        all.map((s) => [h("span", { class: `bsq-key${s.dashed ? " dashed" : ""}`, style: `--c: var(--sg-${s.color})` }), h("span", { text: s.label })]),
        h("button", { class: "bsq-seg", text: "clear", onclick: () => host.navigate({ state: { [name]: null } }) }),
      ),
      h("div", { class: "bsq-charts" }, METRICS.map((m) => chart(m, all, w, at))),
    );
  }

  // metric m of each series against step, ± 1 s.e. bands, the page's step marked; hovering
  // reads both charts at one step, a click goes to it
  function chart(m, series, w, at) {
    const H = 150;
    const pad = { l: 46, r: 10, t: 8, b: 18 };
    const lines = series.map((s) => ({
      ...s,
      pts: rows.map((r) => ({ step: r.step, ...s.at(r) })).filter((p) => p.n > 0),
    }));
    const steps = rows.map((r) => r.step);
    const x0 = steps[0];
    const x1 = Math.max(steps.at(-1), x0 + 1);
    let lo = Infinity;
    let hi = -Infinity;
    for (const l of lines)
      for (const p of l.pts) {
        const se = l.dashed ? 0 : p[`${m.key}Se`];
        lo = Math.min(lo, p[m.key] - se);
        hi = Math.max(hi, p[m.key] + se);
      }
    if (!(hi > lo)) [lo, hi] = [(lo || 0) - 0.05, (hi || 0) + 0.05];
    const span = hi - lo;
    [lo, hi] = [lo - span * 0.06, hi + span * 0.06];
    const X = (s) => pad.l + ((s - x0) / (x1 - x0)) * (w - pad.l - pad.r);
    const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
    const path = (pts) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
    const yt = ticks(lo, hi, 4);
    const svg = h(
      "svg",
      { class: "bsq-chart", width: w, height: H },
      yt.map((t) => [h("path", { class: "grid", d: `M${pad.l},${Y(t)}H${w - pad.r}` }), h("text", { class: "tick", x: pad.l - 5, y: Y(t) + 3, "text-anchor": "end", text: m.tick(t, yt.decimals) })]),
      ticks(x0, x1, Math.max(2, Math.floor(w / 90))).map((t) => h("text", { class: "tick", x: X(t), y: H - 4, "text-anchor": "middle", text: `${t}` })),
      lines.map((l) => {
        const key = m.key;
        const se = `${key}Se`;
        const band = l.dashed ? null : path(l.pts.map((p) => [X(p.step), Y(p[key] + p[se])]).concat(l.pts.map((p) => [X(p.step), Y(p[key] - p[se])]).reverse()));
        return h(
          "g",
          { style: `--c: var(--sg-${l.color})`, class: l.dashed ? "ref" : "" },
          band && h("path", { class: "band", d: `${band}Z` }),
          h("path", { class: "line", d: path(l.pts.map((p) => [X(p.step), Y(p[key])])) }),
        );
      }),
      at != null && h("path", { class: "now", d: `M${X(at)},${pad.t}V${H - pad.b}` }),
      hoverStep != null && [
        h("path", { class: "cross", d: `M${X(hoverStep)},${pad.t}V${H - pad.b}` }),
        lines.map((l) => {
          const p = l.pts.find((p) => p.step === hoverStep);
          return p && h("circle", { class: "dot", cx: X(p.step), cy: Y(p[m.key]), r: 4, style: `--c: var(--sg-${l.color})` });
        }),
      ],
    );
    const nearest = (e) => {
      const r = svg.getBoundingClientRect();
      const s = x0 + ((e.clientX - r.left - pad.l) / (w - pad.l - pad.r)) * (x1 - x0);
      let best = steps[0];
      for (const p of steps) if (Math.abs(p - s) < Math.abs(best - s)) best = p;
      return best;
    };
    svg.addEventListener("mousemove", (e) => {
      const step = nearest(e);
      showTip(e, [
        [`step ${step}`, m.title],
        ...lines.map((l) => {
          const p = l.pts.find((p) => p.step === step);
          return [l.label, p ? `${m.full(p[m.key])}${l.dashed ? "" : ` ± ${m.se(p[`${m.key}Se`])}`} · n ${Math.round(p.n)}` : "–"];
        }),
      ]);
      if (hoverStep !== step) {
        hoverStep = step;
        redrawHistory();
      }
    });
    svg.addEventListener("mouseleave", () => {
      hideTip();
      hoverStep = null;
      redrawHistory();
    });
    svg.addEventListener("click", (e) => {
      const step = nearest(e);
      // back to following the latest when the last step is picked
      host.navigate({ step: step === rows.at(-1)?.step ? null : step, replace: true });
    });
    return h("div", { class: "bsq-chart-box" }, h("div", { class: "bsq-chart-title" }, h("b", { text: m.title }), h("span", { class: "dim", text: m.blurb })), svg);
  }

  // the history again, for a new hover step, leaving the boards be
  let pending = false;
  function redrawHistory() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      const node = el.querySelector(".bsq-history");
      const row = current();
      if (!node || !row) return;
      const b = board(row, view.fold);
      node.replaceWith(history(picks(b.rows, b.cols), b, el.clientWidth || 760));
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
    if (top + r.height > document.documentElement.clientHeight - 4) top = e.clientY - r.height - 10;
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
      // a poll that found the run changed: new rows, maybe
      const more = change.run ? await read() : false;
      if (change.location || change.theme || more) draw();
    },
    destroy() {
      resize.disconnect();
      tip.remove();
    },
  };
}
