/* Groupify frontend (vanilla JS, no dependencies).
 * Talks to groupify/server.py: GET /api/config, POST /api/run, GET /api/status, POST /api/stop.
 * Every search view replays a trace recorded by groupify/tracing.py. Formulas are native MathML. */
'use strict';

// ------------------------------------------------------------------ helpers
const $ = (s, r = document) => r.querySelector(s);
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(e.style, v);
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false && kid !== '') e.append(kid.nodeType ? kid : document.createTextNode(kid));
  return e;
}
const NS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) e.append(kid.nodeType ? kid : document.createTextNode(kid));
  return e;
}
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
const int = v => (v == null ? '–' : Number(v).toLocaleString('en'));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const cap = s => (s ? s[0].toUpperCase() + s.slice(1) : s);
const pl = (n, one, many) => `${int(n)} ${n === 1 ? one : (many || one + 's')}`;   // "1 swap", "3 swaps"
const fw = w => String(+Number(w).toFixed(3));                                       // ω without trailing zeros
// availability penalty of a group with no common slot, τ/(τ − α), as a reduced fraction (4/3 by default)
function availNoSlot(p) {
  const gcd = (a, b) => (b ? gcd(b, a % b) : a), n = p.tau, d = p.tau - p.alpha, g = gcd(n, d);
  return d / g === 1 ? `${n / g}` : `${n / g}/${d / g}`;
}
// the availability penalty with the parameters filled in: "(4 − shared slots)/3" by default
function availFormula(p) {
  const d = p.tau - p.alpha;
  return d === 1 ? `${p.tau} − shared slots` : `(${p.tau} − shared slots)/${d}`;
}
const secs = (v, d = 1) => (v == null ? '–' : v < 10 ** -d ? `< ${(10 ** -d).toFixed(d)} s` : `${fmt(v, d)} s`);   // "0.4 s", "< 0.1 s"
const sleep = ms => new Promise(res => setTimeout(res, ms));
// GET with a few retries: a busy local server may refuse a connection for a moment (the page then
// carries on instead of stopping at "Failed to fetch").
async function getRetry(url, tries = 8) {
  for (let k = 1; ; k++) {
    try { return await fetch(url); } catch (e) {
      if (k >= tries) throw new Error('The server cannot be reached. Is python -m groupify.server still running?');
      await sleep(400 * k);
    }
  }
}

// ------------------------------------------------------------------ formulas
// A formula is written once in a small linear syntax and rendered as native MathML:
//   letters -> <mi> (one letter is italic, a word upright), digits -> <mn>, anything else -> <mo>;
//   x_y and x^y are scripts ({...} groups a script), "text" is <mtext>, \ is set difference.
// Brackets and bars get no operator spacing, so c(G) and H(R ∖ G) read as function application.
// rich('Prune if $g + H ≥ UB$') mixes text and formulas; a lone variable ($g$) becomes <var>.
const MATHNS = 'http://www.w3.org/1998/Math/MathML';
function mel(tag, kids, attrs) {
  const e = document.createElementNS(MATHNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  for (const k of kids || []) e.append(k);
  return e;
}
const OP_MAP = {'-': '−', '\\': '∖', '*': '·'};
const FENCES = '()[]{}|';
function M(src) {
  const cs = Array.from(String(src));
  let i = 0, prevOp = true;
  const atom = (script = false) => {
    const c = cs[i];
    if (script && c === '{') { i++; const kids = seq('}'); i++; return kids.length === 1 ? kids[0] : mel('mrow', kids); }
    if (c === '"') { let t = ''; i++; while (i < cs.length && cs[i] !== '"') t += cs[i++]; i++; prevOp = false; return mel('mtext', [t]); }
    const neg = c === '-' && prevOp && /[0-9]/.test(cs[i + 1] || '');
    if (/[0-9]/.test(c) || neg) { let t = neg ? '−' : ''; if (neg) i++; while (i < cs.length && /[0-9.]/.test(cs[i])) t += cs[i++]; prevOp = false; return mel('mn', [t]); }
    if (/[A-Za-z]/.test(c)) { let t = ''; while (i < cs.length && /[A-Za-z]/.test(cs[i])) t += cs[i++]; prevOp = false; return mel('mi', [t]); }
    if (/\p{L}/u.test(c) || c === '∅' || c === '∞') { i++; prevOp = false; return mel('mi', [c]); }
    i++; prevOp = !(c === ')' || c === '|' || c === '′' || c === '}' || c === ']');
    return FENCES.includes(c) ? mel('mo', [c], {lspace: '0', rspace: '0', stretchy: 'false'}) : mel('mo', [OP_MAP[c] || c]);
  };
  const seq = stop => {
    const out = [];
    while (i < cs.length && cs[i] !== stop) {
      if (cs[i] === ' ') { i++; continue; }
      const base = atom();
      let sub = null, sup = null;
      while (cs[i] === '_' || cs[i] === '^') { const k = cs[i++]; const s = atom(true); if (k === '_') sub = s; else sup = s; prevOp = false; }
      out.push(sub && sup ? mel('msubsup', [base, sub, sup]) : sub ? mel('msub', [base, sub]) : sup ? mel('msup', [base, sup]) : base);
    }
    return out;
  };
  return mel('math', seq(null));
}
function rich(str) {
  return String(str).split(/\$([^$]*)\$/).map((part, k) => (k % 2 === 0 ? part : /^\p{L}$/u.test(part) ? h('var', {}, part) : M(part)));
}

// ------------------------------------------------------------------ constants
const TERM = {
  technical: {label: 'Technical skills', short: 'Technical', sym: 'tech', color: '#3d6a8e'},
  speaking: {label: 'Public speaking', short: 'Speaking', sym: 'speak', color: '#c08a2e'},
  leadership: {label: 'Leadership', short: 'Leadership', sym: 'lead', color: '#5b8a5a'},
  background: {label: 'Background diversity', short: 'Background', sym: 'background', color: '#7d5a8c'},
  interest: {label: 'Shared interests', short: 'Interests', sym: 'interest', color: '#b3584e'},
  personality: {label: 'Personality diversity', short: 'Personality', sym: 'personality', color: '#8c6d46'},
  availability: {label: 'Shared availability', short: 'Availability', sym: 'availability', color: '#6f7d8c'},
};
const BG_COLORS = ['#3d6a8e', '#c08a2e', '#5b8a5a', '#7d5a8c', '#b3584e', '#4f8c8a', '#8a8a3e', '#7a7a7a'];
const DAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], PARTS = ['Morning', 'Afternoon', 'Evening'], PART_SHORT = ['Morn.', 'Aft.', 'Eve.'];

const state = {cfg: null, data: null, job: null, tab: 'results', players: [], upload: null, uploadN: null, start: null};
const S = i => state.data.students[i];
const sid = i => S(i).sid;
const small = () => state.data.students.length <= state.cfg.exact_max_n;   // small cohorts start the replays at step 0

// ------------------------------------------------------------- theme and layout
const themeLabel = () => (document.documentElement.dataset.theme === 'dark' ? 'Light mode' : 'Dark mode');
function setTheme(t) {
  document.documentElement.dataset.theme = t; localStorage.setItem('groupify-theme', t);
  $('#theme-btn').textContent = themeLabel();
  if (state.data) showTab(state.tab);
}
$('#theme-btn').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
$('#theme-btn').textContent = themeLabel();
$('#toggle-side').onclick = () => $('#side').classList.toggle('open');

// ------------------------------------------------------------------ tooltip
const tip = $('#tooltip');
function showTip(content, x, y) {
  tip.replaceChildren(content); tip.style.display = 'block';
  const r = tip.getBoundingClientRect();
  tip.style.left = clamp(x + 14, 8, innerWidth - r.width - 8) + 'px';
  tip.style.top = clamp(y + 14, 8, innerHeight - r.height - 8) + 'px';
}
function hideTip() { tip.style.display = 'none'; }

// -------------------------------------------------------------- small widgets
function section(title, o = {}, ...content) {
  return h('section', {class: 'sec' + (o.cls ? ' ' + o.cls : '')},
    h('header', {class: 'sec-h'}, h('h2', {}, rich(title)), o.aside || null, o.help ? helpBtn(o.help) : null), content);
}
function note(text) { return h('p', {class: 'note'}, rich(text)); }
function status(text, kind) { return h('span', {class: 'status ' + (kind || '')}, text); }
function chip(i, moved) {
  const s = S(i), c = BG_COLORS[s.background % BG_COLORS.length];
  const title = `${s.sid} · ${s.background_name}\nTechnical: ${s.technical ? 'yes' : 'no'} · Speaking ${s.speaking}/5 · ` +
    `${s.prefers_lead ? 'Prefers to lead' : s.can_lead ? 'Comfortable leading' : 'Does not lead'}\n` +
    `Reserved–outgoing ${s.reserved_outgoing} · Creative–analytical ${s.creative_analytical}\n` +
    `Interests: ${s.interests.join(', ') || '–'}\nFree slots: ${s.slots.length}`;
  return h('span', {class: 'chip' + (moved ? ' moved' : ''), title}, h('i', {style: {background: c}}), s.sid);
}
function commonSlots(members) {
  let c = null;
  for (const i of members) { const s = new Set(S(i).slots); c = c ? c.filter(x => s.has(x)) : [...s]; }
  return c || [];
}
function weekGrid(members) {
  const count = new Map(), com = new Set(commonSlots(members));
  for (const i of members) for (const b of S(i).slots) count.set(b, (count.get(b) || 0) + 1);
  const g = h('div', {class: 'week', title: 'Week: columns Monday to Sunday, rows morning, afternoon, evening'});
  g.append(h('span'), ...DAYS.map(d => h('span', {class: 'lab'}, d[0])));
  for (let p = 0; p < 3; p++) {
    g.append(h('span', {class: 'lab row'}, PART_SHORT[p]));
    for (let d = 0; d < 7; d++) {
      const b = d * 3 + p, n = count.get(b) || 0;
      g.append(h('span', {class: 'c' + (com.has(b) ? ' common' : n ? ' some' : ''),
        title: `${DAYS[d]} ${PARTS[p]}: ${n}/${members.length} free${com.has(b) ? ' (common slot)' : ''}`}));
    }
  }
  return g;
}
function termBars(terms) {
  const w = state.data.params, box = h('div', {class: 'terms'});
  for (const t of state.data.terms) {
    const max = w['w_' + t] || 1, v = terms[t] || 0;
    box.append(h('div', {class: 't', title: `${TERM[t].label}: w·P = ${fmt(v, 3)} (max ${fmt(max, 1)})`},
      h('span', {}, TERM[t].short), h('span', {class: 'track'}, h('i', {style: {width: (v / max * 100) + '%'}})), h('span', {class: 'num'}, fmt(v, 2))));
  }
  return box;
}
function groupCard(k, members, o = {}) {
  const com = commonSlots(members);
  return h('div', {class: 'gcard' + (o.hot ? ' hot' : '')},
    h('div', {class: 'gh'}, h('b', {}, `Group ${k}`),
      h('span', {}, `${pl(members.length, 'student')} · ${pl(com.length, 'common slot')}`, o.cost != null ? [' · ', M(`c(G) = ${fmt(o.cost)}`)] : null)),
    h('div', {class: 'chips'}, members.map(i => chip(i, o.moved && o.moved.has(i)))),
    h('div', {class: 'gbody'}, weekGrid(members), o.terms ? termBars(o.terms) : h('span')));
}
function figures(items) {
  return h('div', {class: 'figures'}, items.filter(Boolean).map(it => (it.nodeType ? it : (([label, value, sub]) =>
    h('div', {class: 'fig'}, h('div', {class: 'l'}, rich(label)), h('div', {class: 'v'}, value), sub ? h('div', {class: 's'}, sub) : null))(it))));
}
function stats(items) {
  return h('div', {class: 'stats'}, items.filter(Boolean).map(([v, l, title]) => h('div', {class: 'stat' + (title ? ' has-tip' : ''), title: title || null}, h('div', {class: 'v'}, v), h('div', {class: 'l'}, rich(l)))));
}
function barList(title, rows) {
  const max = Math.max(1, ...rows.map(r => r.n));
  return h('div', {class: 'barlist'}, h('h3', {}, title), rows.map(r => h('div', {class: 'brow'},
    h('span', {class: 'bl'}, r.color ? h('i', {class: 'sw', style: {background: r.color}}) : null, r.name),
    h('span', {class: 'track'}, h('i', {style: {width: (r.n / max * 100) + '%', background: r.color || ''}})),
    h('span', {class: 'num'}, r.n))));
}
function legend(items) { return h('div', {class: 'legend'}, items.map(([c, t]) => h('span', {}, h('i', {style: {background: c}}), rich(t)))); }
function bgLegend() { return legend(state.data.backgrounds.map((b, i) => [BG_COLORS[i % BG_COLORS.length], b])); }
function keyList(pairs) { return h('dl', {class: 'keylist'}, pairs.map(([k, v]) => [h('dt', {}, rich(k)), h('dd', {}, rich(v))])); }
function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], {type: 'text/csv;charset=utf-8'}));
  const a = h('a', {href: url, download: name});
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ------------------------------------------------------------------- charts
// The SVG holds the marks and tick numbers; legend and axis titles are HTML, so they can hold formulas.
function niceTicks(lo, hi, n = 5) {
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  const step = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function chartBox(svg, {keys = [], xlabel, ylabel} = {}) {
  return h('figure', {class: 'chart'},
    keys.length || ylabel ? h('div', {class: 'chart-top'}, h('span', {class: 'ylabel'}, ylabel ? rich(ylabel) : null), keys.length ? legend(keys) : null) : null,
    svg, xlabel ? h('figcaption', {}, rich(xlabel)) : null);
}
// fit: the y axis covers the data range (otherwise it starts at 0)
function lineChart({series, xlabel, ylabel, hlines = [], vlines = [], w = 560, ht = 210, stepLine = false, fit = false}) {
  const m = {l: 46, r: 14, t: 10, b: 24}, pts = series.flatMap(s => s.points);
  if (!pts.length) return {el: note('No data.'), setMarker() {}};
  const svg = sv('svg', {viewBox: `0 0 ${w} ${ht}`});
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]).concat(hlines.map(l => l.y));
  const lo = Math.min(...ys), hi = Math.max(...ys), span = (hi - lo) || Math.abs(hi) * 0.05 || 0.5;
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = fit ? lo - span * 0.12 : Math.min(0, lo), y1 = hi, pad = (fit ? span : (y1 - y0)) * 0.08 || 0.5;
  const X = v => m.l + (v - x0) / ((x1 - x0) || 1) * (w - m.l - m.r);
  const Y = v => ht - m.b - (v - y0) / ((y1 + pad - y0) || 1) * (ht - m.t - m.b);
  const intY = pts.every(p => Number.isInteger(p[1]));                 // counts: no fractional ticks
  for (const t of niceTicks(y0, y1 + pad)) if (t >= y0 && (!intY || Number.isInteger(t))) svg.append(sv('line', {x1: m.l, x2: w - m.r, y1: Y(t), y2: Y(t), stroke: css('--grid')}), sv('text', {x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end'}, +t.toFixed(3)));
  for (const t of niceTicks(x0, x1).filter(t => !xs.every(Number.isInteger) || Number.isInteger(t))) svg.append(sv('text', {x: X(t), y: ht - m.b + 15, 'text-anchor': 'middle'}, t));
  svg.append(sv('line', {x1: m.l, x2: w - m.r, y1: ht - m.b, y2: ht - m.b, stroke: css('--hair-strong')}));
  for (const l of hlines) svg.append(sv('line', {x1: m.l, x2: w - m.r, y1: Y(l.y), y2: Y(l.y), stroke: l.color, 'stroke-dasharray': '5 4'}), sv('text', {x: w - m.r, y: Y(l.y) - 4, 'text-anchor': 'end', style: `fill:${l.color}`}, l.label || ''));
  for (const l of vlines) svg.append(sv('line', {x1: X(l.x), x2: X(l.x), y1: m.t, y2: ht - m.b, stroke: l.color, 'stroke-dasharray': '5 4'}), sv('text', {x: X(l.x) + 5, y: m.t + 10, style: `fill:${l.color}`}, l.label || ''));
  for (const s of series) {
    let d = '';
    s.points.forEach((p, i) => { d += i ? (stepLine ? `H${X(p[0])}V${Y(p[1])}` : `L${X(p[0])} ${Y(p[1])}`) : `M${X(p[0])} ${Y(p[1])}`; });
    if (!s.dotsOnly) svg.append(sv('path', {d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 1.6}));
    if (s.dots) for (const p of s.points) svg.append(sv('circle', {cx: X(p[0]), cy: Y(p[1]), r: s.dotR || 2.6, fill: s.color}));
  }
  const mk = sv('line', {x1: 0, x2: 0, y1: m.t, y2: ht - m.b, stroke: css('--t-current'), 'stroke-width': 1.2, visibility: 'hidden'});
  svg.append(mk);
  return {el: chartBox(svg, {keys: series.map(s => [s.color, s.name]), xlabel, ylabel}),
    setMarker(x) { mk.setAttribute('x1', X(x)); mk.setAttribute('x2', X(x)); mk.setAttribute('visibility', 'visible'); }};
}
function hbars(rows, {w = 560} = {}) {
  const ht = 28 * rows.length + 10, lab = 150, max = Math.max(...rows.map(r => r.v + (r.err || 0))) * 1.08;
  const svg = sv('svg', {viewBox: `0 0 ${w} ${ht}`}), X = v => lab + v / max * (w - lab - 60);
  rows.forEach((r, i) => {
    const y = 6 + i * 28;
    svg.append(sv('text', {x: lab - 10, y: y + 13, 'text-anchor': 'end', class: 'lab'}, r.label),
      sv('rect', {x: lab, y: y + 2, width: Math.max(1, X(r.v) - lab), height: 14, fill: r.color}));
    if (r.err) svg.append(sv('line', {x1: X(r.v - r.err), x2: X(r.v + r.err), y1: y + 9, y2: y + 9, stroke: css('--ink'), 'stroke-width': 1.2}));
    svg.append(sv('text', {x: X(r.v + (r.err || 0)) + 6, y: y + 13, class: 'val'}, fmt(r.v, 2)));
  });
  return chartBox(svg);
}
// Grouped bars on a log axis (log10(1 + v)): one bar per category side by side, so that a small
// category stays readable next to a large one (stacked bars on a log axis distort the upper parts).
function groupedBars(rows, keys, colors, names, {xlabel, w = 560, ht = 220, tip} = {}) {
  const m = {l: 50, r: 12, t: 10, b: 24}, svg = sv('svg', {viewBox: `0 0 ${w} ${ht}`});
  const top = Math.max(1, ...rows.flatMap(r => keys.map(k => r[k] || 0)));
  const f = v => Math.log10(1 + v), T = f(top) * 1.04;
  const Y = v => ht - m.b - f(v) / T * (ht - m.t - m.b), bw = (w - m.l - m.r) / Math.max(rows.length, 1);
  const steps = top < 1000 ? [1, 2, 5, 10, 20, 50, 100, 200, 500] : [1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9];
  for (const t of [0, ...steps.filter(t => t <= top)]) svg.append(sv('line', {x1: m.l, x2: w - m.r, y1: Y(t), y2: Y(t), stroke: css('--grid')}), sv('text', {x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end'}, t >= 1e6 ? (t / 1e6) + 'M' : t >= 1000 ? (t / 1000) + 'k' : t));
  const pad = Math.min(8, bw * 0.15), sub = (bw - 2 * pad) / keys.length;
  rows.forEach((r, i) => {
    keys.forEach((k, j) => {
      const v = r[k] || 0;
      if (v > 0) svg.append(sv('rect', {x: m.l + i * bw + pad + j * sub, width: Math.max(1, sub - 1), y: Y(v), height: Math.max(0, Y(0) - Y(v)), fill: colors[j]},
        sv('title', {}, tip ? tip(r, j, v) : `${r.depth} · ${names[j]}: ${v.toLocaleString('en')}`)));
    });
    svg.append(sv('text', {x: m.l + i * bw + bw / 2, y: ht - m.b + 15, 'text-anchor': 'middle'}, r.depth));
  });
  return chartBox(svg, {keys: keys.map((k, j) => [colors[j], names[j]]), xlabel, ylabel: 'Nodes (log scale)'});
}

// ------------------------------------------------------------------- player
const ICON = {first: 'M3.5 3v10M13 3 6 8l7 5z', prev: 'M11 3 4 8l7 5z', play: 'M5 3l8 5-8 5z', pause: 'M4.5 3h2.5v10H4.5zM9 3h2.5v10H9z', next: 'M5 3l7 5-7 5z', last: 'M12.5 3v10M3 3l7 5-7 5z'};
const icon = name => sv('svg', {viewBox: '0 0 16 16', width: 12, height: 12, 'aria-hidden': 'true'}, sv('path', {d: ICON[name], fill: 'currentColor', stroke: 'currentColor', 'stroke-width': 1.4, 'stroke-linejoin': 'round'}));
function Player(max, onChange, {speed = 4} = {}) {
  let step = 0, timer = null, acc = 0;
  const slider = h('input', {type: 'range', min: 0, max, value: 0, step: 1, 'aria-label': 'Step'});
  const lab = h('span', {class: 'lab'});
  const sp = h('select', {'aria-label': 'Speed'}, [[1, '1 step/s'], [4, '4 steps/s'], [15, '15 steps/s'], [60, '60 steps/s'], [250, 'Turbo']].map(([v, t]) => h('option', {value: v, selected: v === speed}, t)));
  const play = h('button', {title: 'Play / pause', 'aria-label': 'Play'}, icon('play'));
  const set = v => { step = clamp(Math.round(v), 0, max); slider.value = step; lab.textContent = `Step ${step} / ${max}`; onChange(step); };
  const stop = () => { if (timer) { clearInterval(timer); timer = null; play.replaceChildren(icon('play')); } };
  play.onclick = () => {
    if (timer) return stop();
    if (step >= max) set(0);
    play.replaceChildren(icon('pause'));
    timer = setInterval(() => { acc += Number(sp.value) * 0.05; const n = Math.floor(acc); acc -= n; if (n) set(step + n); if (step >= max) stop(); }, 50);
  };
  slider.oninput = () => { stop(); set(slider.value); };
  const btn = (name, title, fn) => h('button', {title, 'aria-label': title, onclick: () => { stop(); fn(); }}, icon(name));
  const el = h('div', {class: 'player'}, btn('first', 'First step', () => set(0)), btn('prev', 'Previous step', () => set(step - 1)), play,
    btn('next', 'Next step', () => set(step + 1)), btn('last', 'Last step', () => set(max)), slider, lab, sp);
  const api = {el, set, stop, get step() { return step; }};
  state.players.push(api);
  return api;
}
function stopPlayers() { state.players.forEach(p => p.stop()); state.players = []; hideTip(); }

// ---------------------------------------------------------------- tree view
class TreeView {
  constructor(host, {height = 520, colW = 90, rowH = 14, kmin = 0.25, leafH = null, onSelect, onHover} = {}) {
    Object.assign(this, {host, height, colW, rowH, kmin, leafH});
    this.onSelect = onSelect || (() => {}); this.onHover = onHover || (() => {});
    this.canvas = h('canvas', {'aria-label': 'Search tree'});
    host.append(this.canvas, h('div', {class: 'hint2'}, 'Hover a node for details · Drag to pan · Wheel to zoom · Click to pin'));
    this.k = 1; this.tx = 20; this.ty = 20; this.nodes = []; this.styleFn = () => ({}); this.selected = null; this.pending = false;
    this._bind();
  }
  setTree(nodes) {
    this.nodes = nodes; this.byId = new Map(nodes.map(n => [n.id, n]));
    const kids = new Map(), roots = [];
    for (const n of nodes) {
      if (n.p !== -1 && this.byId.has(n.p)) { if (!kids.has(n.p)) kids.set(n.p, []); kids.get(n.p).push(n); } else roots.push(n);
    }
    let row = 0;
    const place = n => {
      const ks = kids.get(n.id); n._x = n.d * this.colW;
      if (!ks) { n._y = row; row += this.leafH ? this.leafH(n) : this.rowH; return; }
      ks.forEach(place); n._y = (ks[0]._y + ks[ks.length - 1]._y) / 2;
    };
    roots.forEach(place);
    this.fit();
  }
  fit() {
    const W = this.host.clientWidth || 800, mx = Math.max(1, ...this.nodes.map(n => n._x)), my = Math.max(1, ...this.nodes.map(n => n._y));
    this.k = clamp(Math.min((W - 80) / mx, (this.height - 40) / my), this.kmin, 2.5);
    this.tx = 30; this.ty = Math.max(20, (this.height - my * this.k) / 2); this.redraw();
  }
  centerOn(n) { this.tx = this.host.clientWidth / 2 - n._x * this.k; this.ty = this.height / 2 - n._y * this.k; this.redraw(); }
  // Pan and zoom to a readable zoom (TreeView.READ_K: nodes clearly apart) centred on node `at`. Without
  // `at`, fit the path `ids` (root first) if it fits at that zoom, else centre on its last node.
  show(ids, at = null) {
    const ns = ids.map(id => this.byId.get(id)).filter(Boolean);
    if (!ns.length) return;
    const W = this.host.clientWidth || 800, pad = 40, xs = ns.map(n => n._x), ys = ns.map(n => n._y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const kfit = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1), (this.height - 2 * pad) / Math.max(y1 - y0, 1));
    const fits = !at && kfit >= TreeView.READ_K, end = at || ns[ns.length - 1];
    this.k = fits ? Math.min(kfit, 2.5) : TreeView.READ_K;
    const [cx, cy] = fits ? [(x0 + x1) / 2, (y0 + y1) / 2] : [end._x, end._y];
    this.tx = W / 2 - cx * this.k; this.ty = this.height / 2 - cy * this.k; this.redraw();
  }
  redraw() { if (this.pending) return; this.pending = true; requestAnimationFrame(() => { this.pending = false; this.draw(); }); }
  draw() {
    const dpr = window.devicePixelRatio || 1, W = this.host.clientWidth, H = this.height, c = this.canvas;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.height = H + 'px'; }
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    ctx.save(); ctx.translate(this.tx, this.ty); ctx.scale(this.k, this.k);
    const st = new Map();
    for (const n of this.nodes) { const s = this.styleFn(n); if (s) st.set(n.id, s); }
    this.styles = st;
    const lw = 1 / this.k, edge = css('--hair-strong');
    for (const n of this.nodes) {
      const s = st.get(n.id), p = this.byId.get(n.p);
      if (!s || !p || !st.has(p.id)) continue;
      ctx.strokeStyle = s.edge || edge; ctx.lineWidth = (s.edgeW || 1) * lw;
      ctx.setLineDash(s.dash ? [5 * lw, 4 * lw] : []);       // dashed: a part of the search that is not drawn step by step
      ctx.beginPath(); ctx.moveTo(p._x, p._y); ctx.lineTo(n._x, n._y); ctx.stroke();
    }
    ctx.setLineDash([]);
    const rs = 1 / Math.pow(this.k, 0.7), order = [...st.entries()].sort((a, b) => (a[1].z || 0) - (b[1].z || 0));
    for (const [id, s] of order) {
      const n = this.byId.get(id); ctx.beginPath();
      ctx.arc(n._x, n._y, (s.r || 4) * rs, 0, 6.2832);
      if (s.hollow) { ctx.fillStyle = css('--paper'); ctx.fill(); ctx.strokeStyle = s.fill; ctx.lineWidth = 2 * lw; ctx.stroke(); ctx.beginPath(); ctx.arc(n._x, n._y, (s.r || 4) * rs, 0, 6.2832); }
      else { ctx.fillStyle = s.fill; ctx.fill(); }
      if (s.cross) { const r = (s.r || 4) * rs * 1.2; ctx.strokeStyle = s.fill; ctx.lineWidth = 1.5 * lw; ctx.beginPath(); ctx.moveTo(n._x - r, n._y - r); ctx.lineTo(n._x + r, n._y + r); ctx.moveTo(n._x + r, n._y - r); ctx.lineTo(n._x - r, n._y + r); ctx.stroke(); }
      if (s.ring || this.selected === id || this.hover === id) { ctx.strokeStyle = this.selected === id || this.hover === id ? css('--ink') : s.ring; ctx.lineWidth = 2 * lw; ctx.stroke(); }
    }
    if (this.k > 0.7) {
      ctx.fillStyle = css('--muted'); ctx.font = `${11 / this.k}px ${css('--mono') || 'monospace'}`;
      for (const [id, s] of order) if (s.label) { const n = this.byId.get(id); ctx.fillText(s.label, n._x + 8 * rs, n._y - 6 * rs); }
    }
    ctx.restore();
  }
  nodeAt(e) {
    const r = this.canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bd = 144;
    for (const [id] of (this.styles || [])) {
      const n = this.byId.get(id), dx = n._x * this.k + this.tx - mx, dy = n._y * this.k + this.ty - my, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = n; }
    }
    return best;
  }
  _bind() {
    const c = this.canvas; let drag = null;
    c.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty, moved: false}; c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', e => {
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
        this.tx = drag.tx + dx; this.ty = drag.ty + dy; hideTip(); this.redraw(); return;
      }
      const n = this.nodeAt(e), id = n ? n.id : null;
      if (id !== this.hover) { this.hover = id; this.redraw(); }
      if (n) this.onHover(n, e.clientX, e.clientY); else hideTip();
    });
    c.addEventListener('pointerleave', () => { this.hover = null; hideTip(); this.redraw(); });
    c.addEventListener('pointerup', e => { if (drag && !drag.moved) { const n = this.nodeAt(e); if (n) { this.selected = n.id; this.onSelect(n); this.redraw(); } } drag = null; });
    c.addEventListener('wheel', e => {
      e.preventDefault();
      const r = c.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, k2 = clamp(this.k * Math.pow(1.0015, -e.deltaY), 0.01, 12);
      this.tx = mx - (mx - this.tx) * k2 / this.k; this.ty = my - (my - this.ty) * k2 / this.k; this.k = k2; this.redraw();
    }, {passive: false});
    window.addEventListener('resize', () => this.redraw());
  }
}
TreeView.READ_K = 1;

// --------------------------------------------------------------------- help
function modal(...content) {
  const back = h('div', {class: 'modal-back', onclick: e => { if (e.target === back) back.remove(); }},
    h('div', {class: 'modal', role: 'dialog'}, h('button', {class: 'btn close', onclick: () => back.remove()}, 'Close'), content));
  document.body.append(back);
  const esc = e => { if (e.key === 'Escape') { back.remove(); removeEventListener('keydown', esc); } };
  addEventListener('keydown', esc);
}
function helpBtn(fn) { return h('button', {class: 'help-btn', title: 'How to read this view', onclick: fn}, 'How to read this'); }
// The search problem behind the trees, in four lines (the first thing every tree help shows).
function problemBlock() {
  return h('div', {class: 'problem'}, h('h4', {}, 'The search problem'), keyList([
    ['State', 'The set $R$ of students who do not have a group yet.'],
    ['Action', 'Form one valid group $G$ that contains the anchor $a(R)$, the most constrained student left (fewest free slots). The new state is $R ∖ G$.'],
    ['Cost', 'The cost $c(G)$ of the new group: its weighted penalties. A partition costs $C(𝒫) = ∑ c(G)$.'],
    ['Start, goal', 'Start: $R$ = all students. Goal: $R = ∅$, everyone has a group.']]));
}
function treeDiagram(kind) {
  // a tiny tree: root R = all students, edges = complete groups G, nodes = remaining set R \ G
  const c = {exp: css('--t-expanded'), fr: css('--t-frontier'), cur: css('--t-current'), path: css('--t-path'), pr: css('--t-pruned'), seen: css('--t-seen'), mut: css('--hair-strong')};
  const svg = sv('svg', {viewBox: '0 0 680 250'});
  const label = (x, y, w, ht, content, cls) => {         // HTML (with MathML) inside the SVG
    const fo = sv('foreignObject', {x: x - w / 2, y, width: w, height: ht});
    fo.append(h('div', {class: 'dlabel ' + (cls || '')}, h('span', {}, content)));
    svg.append(fo);
  };
  const node = (x, y, fill, top, sub, cross, ghost) => {      // ghost: never tried (dashed outline)
    svg.append(sv('circle', ghost ? {cx: x, cy: y, r: 10, fill: 'none', stroke: fill, 'stroke-width': 1.6, 'stroke-dasharray': '4 3'} : {cx: x, cy: y, r: 10, fill}));
    if (cross) svg.append(sv('path', {d: `M${x - 6} ${y - 6}L${x + 6} ${y + 6}M${x + 6} ${y - 6}L${x - 6} ${y + 6}`, stroke: '#fff', 'stroke-width': 2.2}));
    if (top || sub) label(x, y + 13, 150, 42, [h('div', {class: 'top'}, rich(top)), sub ? h('div', {}, rich(sub)) : null]);
  };
  const edge = (x1, y1, x2, y2, text, color, dashed) => {
    svg.append(sv('line', {x1, y1, x2, y2, stroke: color || c.mut, 'stroke-width': 1.6, ...(dashed ? {'stroke-dasharray': '5 4'} : {})}));
    if (text) label((x1 + x2) / 2, (y1 + y2) / 2 - 11, 130, 22, rich(text), 'edge');
  };
  if (kind === 'astar') {
    edge(70, 125, 250, 55, '$G = {a, b, c}$', c.path); edge(70, 125, 250, 125, '$G = {a, d, e}$'); edge(70, 125, 250, 195, '$G = {a, f, g, h}$');
    edge(250, 55, 450, 55, '$G = {d, i, j}$', c.path); edge(250, 55, 450, 125, '$G = {d, k, l}$');
    edge(450, 55, 620, 55, '', c.path);
    node(70, 125, c.exp, '$R = "all students"$', '$g = 0$');
    node(250, 55, c.exp, '$R ∖ {a, b, c}$', '$g = c(G)$');
    node(250, 125, c.fr, 'Waiting', 'In the frontier');
    node(250, 195, c.fr, 'Waiting', '');
    node(450, 55, c.cur, 'Expanded now', 'Lowest $f_ω$');
    node(450, 125, c.fr, 'Waiting', '');
    node(620, 55, c.path, '$R = ∅$', 'Goal');
  } else {
    // children in order of c(G) + H: G_1 is expanded, G_2 fails the bound, G_3 is never tried (early break)
    edge(70, 125, 250, 55, '$G_1$'); edge(70, 125, 250, 125, '$G_2$'); edge(70, 125, 250, 195, '$G_3$', c.mut, true);
    edge(250, 55, 450, 35, '$G_4$'); edge(250, 55, 450, 95, '$G_5$');
    node(70, 125, c.exp, '$R = "all students"$', 'Expanded');
    node(250, 55, c.exp, '$g + H < UB$', 'Expanded');
    node(250, 125, c.pr, '$g + H ≥ UB$', 'Pruned by the bound', true);
    node(250, 195, c.pr, 'Never tried', 'Early break: pruned too', false, true);
    node(450, 35, c.path, '$R = ∅$, new $UB$', 'Complete partition');
    node(450, 95, c.seen, 'Already seen', 'Same $R$, lower $g$');
  }
  return svg;
}
const dot = v => h('span', {class: 'dot', style: {background: css(v)}});
const HELP = {
  astar: () => modal(h('h2', {}, 'Reading the restricted A* tree'),
    problemBlock(),
    h('p', {}, 'Every step closes one complete group, so the tree is shallow (one level per group) but very wide.'),
    treeDiagram('astar'),
    keyList([['Node', 'A state: the set $R$ of students still without a group. The root is $R$ = all students; a leaf with $R = ∅$ is a complete partition.'],
      ['Edge', 'One complete group $G$ that contains the anchor $a(R)$. Following it removes $G$ from $R$.'],
      ['$g$', 'Cost already paid: the sum of $c(G)$ over the groups closed on the path from the root.'],
      ['$H$', 'An optimistic estimate of the cost still needed to group $R$. It never overestimates (admissible).'],
      ['$f_ω$', 'Priority $f_ω = g + ω·H$. The frontier node with the lowest $f_ω$ is expanded next.'],
      ['$ω$', 'With $ω = 1$ this is plain A*: with every child kept it finds the optimum. A larger $ω$ trusts the estimate more and behaves more like greedy best-first search, which expands whatever looks closest to the goal: much faster, but without an optimality guarantee.'],
      ['Top-$M$', 'A beam: of the children of an expanded node, only the $M$ with the lowest $f_ω$ are kept; the others are dropped for good. A kept child enters the frontier unless its set $R$ was already reached with a lower or equal $g$.']]),
    h('p', {}, rich('Groupify runs this search several times with different $ω$ (the starting partitions); the view shows the start that led to the final partition. The selector next to the title shows the others.')),
    h('h4', {}, 'Colours'),
    h('div', {class: 'keys'},
      dot('--t-expanded'), h('span', {}, 'Expanded: its successors were evaluated'),
      dot('--t-frontier'), h('span', {}, 'In the frontier: added, waiting to be expanded'),
      dot('--t-current'), h('span', {}, rich('The node expanded at the current step (always the lowest $f_ω$ in the frontier)')),
      dot('--t-path'), h('span', {}, 'The path to the partition that was found'))),
  bnb: () => modal(h('h2', {}, 'Reading the DFS branch & bound tree'),
    problemBlock(),
    h('p', {}, rich('Depth-first search over the same states as A*. It starts with an upper bound $UB$ equal to the hill-climbing cost and keeps only the best partition found so far.')),
    treeDiagram('bnb'),
    keyList([['$UB$', 'Upper bound: the cost of the best complete partition known. It only goes down.'],
      ['$g + H$', 'Cost already paid plus the optimistic estimate of the rest.'],
      ['Prune', 'If $g + H ≥ UB$, no partition below this node can beat $UB$, so its whole subtree is skipped.'],
      ['Order', 'Children are tried by increasing $c(G) + H(R ∖ G)$. This finds good partitions early, so $UB$ drops quickly and more branches are pruned. And as soon as one child is pruned, every later child would be too: they are pruned at once without being tried (early break, dashed in the diagram).'],
      ['Optimal', 'If the search finishes, the best partition is proven optimal. If it hits its time limit, it is the best one found.']]),
    h('h4', {}, 'Colours and counters'),
    h('div', {class: 'keys'},
      dot('--t-expanded'), h('span', {}, rich('Expanded: $g + H < UB$, its children are searched')),
      dot('--t-pruned'), h('span', {}, rich('Pruned by the bound: $g + H ≥ UB$. The counter also includes the later siblings pruned by the early break')),
      dot('--t-seen'), h('span', {}, rich('Already seen: the same set $R$ was already searched with a lower or equal $g$')),
      dot('--t-goal'), h('span', {}, rich('Complete partition ($R = ∅$, no children) that lowered $UB$ (new best)')),
      dot('--t-goal-old'), h('span', {}, rich('Complete partition that did not beat $UB$')))),
  hill: () => modal(h('h2', {}, 'Reading hill climbing'),
    h('div', {class: 'problem'}, h('h4', {}, 'The search problem'), keyList([
      ['State', 'A complete partition $𝒫$ of the students into valid groups.'],
      ['Action', 'Swap two students between two groups $p$ and $q$. Group sizes never change; a swap is allowed only if both new groups still share at least $α$ free slots.'],
      ['Cost', 'The total cost $C(𝒫) = ∑ c(G)$.'],
      ['Start, stop', 'Start: a partition found by restricted A*. Stop: no swap lowers the cost (a local optimum).']])),
    keyList([['$ΔC$', 'Change of the total cost: $ΔC = (c(G_p′) + c(G_q′)) − (c(G_p) + c(G_q))$. Only the two modified groups are scored again.'],
      ['Best improvement', 'Every allowed swap is evaluated and the one with the most negative $ΔC$ is applied.'],
      ['Local optimum', 'When no swap has $ΔC < 0$ (or after $I_{max}$ swaps) the climb stops.'],
      ['Starts', 'The climb is repeated from $R_{HC}$ different starting partitions (restricted A* with different $ω$); the best result is kept. The view shows the climb that produced it.']]),
    h('p', {}, 'Marked students have just changed group; the two groups involved carry a coloured rule.')),
  heuristic: () => modal(h('h2', {}, rich('The heuristic $H(R)$')),
    problemBlock(),
    h('p', {}, rich('$H(R)$ is a lower bound on the cost still needed to group the students in $R$. It never overestimates (admissible), so DFS-BB may prune any node with $g + H ≥ UB$ without losing the optimum. Restricted A* ranks its successors with the same $H$, inside $f_ω = g + ω·H$.')),
    keyList([['Technical', '$w·max(0, m·k_{low} − T_R)/m$: at least $k_{low}$ groups, each wants $m$ technical students.'],
      ['Speaking', '$w·max(0, k_{low} − Q_R)·(ρ − r_{low})/(ρ − 1)$: a group without a confident speaker has at best the rating $r_{low}$, the highest rating below $ρ$ left in $R$.'],
      ['Leadership', '$w·min_k$ of (too many students who prefer to lead + groups without anyone able to lead).'],
      ['Background', '$w·max(0, n − ∑_c min(n_c, k_{high}))/(B − 1)$: repeated backgrounds that no grouping can avoid.'],
      ['Availability', '$w·(d_{(1)} + d_{(B+1)} + …)$: students with few free slots force a penalty on their group.'],
      ['$S_{IP}$', 'Interests and personality: each remaining student pays at least its cheapest share of these two terms over the valid groups it can join; $S_{IP}$ is the sum of these shares.'],
      ['$H_{count}$', 'The sum of the six terms above.'],
      ['$S$', 'Each remaining student $i$ pays at least its cheapest share $c(G)/|G|$ over the valid groups it can join; $S$ is the sum of these shares over $R$.'],
      ['$H$', '$max(H_{count}, S)$: both are lower bounds, so the larger one is one too.']]),
    h('p', {}, rich('The chart compares $H_{count}$ and $S$ with the cost that the final partition still pays after each group: both must stay below that curve, and $H$ is the higher of the two.'))),
};

// ------------------------------------------------------------- form and run
const F = {}, DEF = {}, ROW = {}, GROUP_OF = {}, SUBTITLE = {};   // inputs, defaults, rows and section of each tracked field
const BUSY = 'A run is in progress — Stop it first';
let section_ = null;                                     // the section the next tracked input belongs to
function numInput(name, value, o = {}) {
  const input = o.check ? h('input', {type: 'checkbox', checked: !!value})
    : h('input', {type: 'number', value: value ?? '', step: o.step || 1, min: o.min, max: o.max, placeholder: o.ph || '', 'aria-label': o.aria || name});
  F[name] = input;
  if (section_) {
    DEF[name] = o.check ? !!value : (value ?? null); GROUP_OF[name] = section_;
    input.addEventListener('input', markModified); input.addEventListener('change', markModified);
  }
  return input;
}
function field(name, sym, label, value, o = {}) {
  const input = numInput(name, value, o);
  const row = h('label', {class: 'field', title: o.tip || ''}, h('span', {}, sym ? h('span', {class: 'sym'}, M(sym)) : null, rich(label)), input);
  if (section_) ROW[name] = row;
  return row;
}
function selectField(name, label, options, o = {}) {
  F[name] = h('select', {id: 'f-' + name}, options.map(([v, t]) => h('option', {value: v}, t)));
  return h('label', {class: 'field stacked', title: o.tip || ''}, h('span', {}, label), F[name]);
}
function fieldValue(name) {
  const e = F[name];
  if (e.type === 'checkbox') return e.checked;
  return e.value === '' ? null : Number(e.value);
}
function setField(name, v) { const e = F[name]; if (e.type === 'checkbox') e.checked = !!v; else e.value = v ?? ''; }
function markModified() {
  const mod = {}, rowMod = new Map();
  for (const name of Object.keys(DEF)) {
    const m = fieldValue(name) !== DEF[name];
    rowMod.set(ROW[name], rowMod.get(ROW[name]) || m);
    F[name].title = m ? `Default: ${DEF[name] ?? 'none'}` : '';
    if (m) mod[GROUP_OF[name]] = true;
  }
  for (const [row, m] of rowMod) row.classList.toggle('mod', m);
  for (const [g, el] of Object.entries(SUBTITLE)) { el.textContent = mod[g] ? 'Modified' : 'Default'; el.classList.toggle('mod', !!mod[g]); }
  $('#resetbtn').disabled = !Object.keys(mod).length;
  updateOmegaNote();
}
function resetDefaults() { for (const name of Object.keys(DEF)) setField(name, DEF[name]); markModified(); }
function collapsible(key, title, ...content) {
  SUBTITLE[key] = h('small', {}, 'Default');
  return h('details', {class: 'group', id: 'sec-' + key}, h('summary', {class: 'gtitle'}, title, SUBTITLE[key]), content);
}
// The datasets of the select: the server's survey (whole, or a fixed subset), a small synthetic example, an upload.
function datasets(cfg) {
  const out = [];
  if (cfg.csv) {
    out.push({key: 'survey', label: `Survey — all ${cfg.survey_n ?? ''} students`, n: cfg.survey_n, ds: {source: 'survey'}});
    out.push({key: 'subset', label: `Survey — ${cfg.survey_subset.subset_n} random students (optimum provable)`, n: cfg.survey_subset.subset_n,
      ds: {source: 'survey', ...cfg.survey_subset}});
  }
  out.push({key: 'example', label: `Small example — ${cfg.example.synthetic_n} made-up students`, n: cfg.example.synthetic_n,
    ds: {source: 'synthetic', ...cfg.example}});
  out.push({key: 'upload', label: 'Upload a CSV', n: null, ds: {source: 'survey'}});
  return out;
}
const DATASETS = [];
const currentDataset = () => DATASETS.find(d => d.key === F.students.value) || DATASETS[0];
function cohortSize() { const d = currentDataset(); return d.key === 'upload' ? state.uploadN : d.n; }
function updateAlgorithm() {
  const n = cohortSize(), max = state.cfg.exact_max_n, opt = F.method.querySelector('option[value=astar]');
  const tooLarge = n != null && n > max;
  opt.disabled = tooLarge;
  const why = tooLarge ? `Exact A* searches every partition: only for ${max} students or fewer (this set has ${n})` : '';
  opt.title = why; F.method.parentElement.title = why;
  if (tooLarge && F.method.value === 'astar') F.method.value = 'pipeline';
}
function buildForm(cfg) {
  const p = cfg.params, s = cfg.search, box = $('#side'); box.innerHTML = '';
  DATASETS.splice(0, DATASETS.length, ...datasets(cfg));
  section_ = null;
  const upload = h('label', {class: 'field stacked'}, h('span', {}, 'CSV file (same columns as the survey)'),
    h('input', {type: 'file', accept: '.csv', onchange: async e => {
      state.upload = e.target.files[0] ? await e.target.files[0].text() : null;
      state.uploadN = state.upload ? state.upload.split(/\r?\n/).filter(l => l.trim()).length - 1 : null;
      updateAlgorithm();
    }}));
  section_ = 'main';
  const sizeRow = h('label', {class: 'field', title: 'Every group has between min and max students'}, h('span', {}, 'Group size'),
    h('span', {class: 'range'}, numInput('A', p.A, {min: 2, aria: 'Minimum group size'}), h('span', {class: 'dash'}, '–'), numInput('B', p.B, {min: 2, aria: 'Maximum group size'})));
  ROW.A = ROW.B = sizeRow;
  box.append(h('div', {class: 'group main'},
    selectField('students', 'Students', DATASETS.map(d => [d.key, d.label])), upload,
    selectField('method', 'Algorithm', [['pipeline', 'Pipeline: restricted A* → hill climbing → DFS-BB'], ['hill', 'Restricted A* + hill climbing'], ['astar', 'Exact A* (small examples only)']]),
    sizeRow,
    field('alpha', '', 'Min. common free slots', p.alpha, {min: 0, tip: 'Every group must share at least this many free time slots in the week'}),
    h('div', {class: 'actions'}, h('button', {class: 'btn primary', id: 'runbtn', onclick: () => run()}, 'Run'),
      h('button', {class: 'btn', id: 'stopbtn', disabled: true, onclick: stop, title: 'Stop and keep the best partition found so far'}, 'Stop')),
    h('div', {class: 'progress', id: 'progress'})));
  F.students.onchange = () => { upload.style.display = F.students.value === 'upload' ? '' : 'none'; updateAlgorithm(); };
  F.students.value = cfg.csv ? 'survey' : 'example';
  F.students.onchange();
  section_ = 'criteria';
  box.append(collapsible('criteria', 'Criteria',
    h('p', {class: 'hint'}, "How much each criterion counts in a group's cost (0 ignores it)."),
    cfg.terms.map(t => field('w_' + t, '', TERM[t].label, p['w_' + t], {step: 0.5, min: 0, tip: `Weight w_${TERM[t].sym}`})),
    h('p', {class: 'hint'}, 'Targets of the criteria:'),
    field('tau', 'τ', 'Free slots a group should share', p.tau, {min: 1, tip: 'Below this many common free slots, a group pays the availability penalty'}),
    field('rho', 'ρ', 'Speaking rating that counts as confident (1–5)', p.rho, {min: 2, max: 5}),
    field('m', 'm', 'Technical students wanted per group', p.m, {min: 1})));
  section_ = 'search';
  const omegaNote = h('p', {class: 'hint', id: 'omega-note'});
  box.append(collapsible('search', 'Search settings',
    field('omega', 'ω', 'ω of the first start', s.omega, {step: 0.5, min: 1.5, tip: 'f = g + ω·H in restricted A*; ω = 1 is plain A*, larger is greedier and faster. The other starts scale ω − 1'}),
    omegaNote,
    field('top_m', 'M', 'Children kept per expansion', s.top_m, {min: 1, ph: 'all', tip: 'Top-M: a beam that keeps only the M best children of each expanded node'}),
    field('r_hc', 'R_{HC}', 'Starting partitions', s.r_hc, {min: 1, tip: 'Restricted A* runs with different ω; hill climbing improves each one'}),
    field('i_max', 'I_{max}', 'Max. swaps per hill climb', s.i_max, {min: 1}),
    field('astar_expansions', '', 'Restricted A* expansions per start', s.astar_expansions, {min: 1, step: 1000, ph: 'no limit', tip: 'A start that reaches this many expansions without a partition is skipped. Counting expansions instead of seconds gives the same result on every computer'}),
    field('bb_time', '', 'DFS-BB time limit (s)', s.bb_time, {min: 0, tip: 'If DFS-BB finishes in time, the result is proven optimal'}),
    h('button', {class: 'btn link', id: 'resetbtn', onclick: resetDefaults, disabled: true}, 'Reset to defaults')));
  section_ = null;
  markModified();
}
// ω of start r is 1 + (ω − 1)·OMEGA_STEPS[r] (groupify/pipeline.py), so the note follows the two fields.
function startOmegas(omega, r) {
  const steps = state.cfg.omega_steps;
  return Array.from({length: Math.max(1, r || 1)}, (_, i) => 1 + (omega - 1) * steps[i % steps.length]);
}
function updateOmegaNote() {
  const w = val('omega'), r = val('r_hc'), el = $('#omega-note');
  if (!el) return;
  if (w == null || r == null || r < 1) { el.textContent = ''; return; }
  if (!(w > 1)) { el.replaceChildren(...rich('Restricted A* needs $ω > 1$.')); return; }
  const ws = startOmegas(w, r);
  el.replaceChildren(...rich(r === 1 ? `The single start uses $ω = ${fw(w)}$.` : `The ${r} starts use $ω$ from ${fw(Math.min(...ws))} to ${fw(Math.max(...ws))}.`));
}
const val = name => (F[name].value === '' ? null : Number(F[name].value));
function readForm() {
  const d = currentDataset(), params = {};
  for (const k of ['A', 'B', 'alpha', 'tau', 'rho', 'm']) params[k] = val(k);
  state.cfg.terms.forEach(t => { params['w_' + t] = val('w_' + t); });
  return {
    dataset: d.key === 'upload' ? {source: 'survey', csv_text: state.upload} : d.ds,
    params, method: F.method.value,
    search: {omega: val('omega'), top_m: val('top_m'), r_hc: val('r_hc'), i_max: val('i_max'), astar_expansions: val('astar_expansions'), bb_time: val('bb_time')},
  };
}
function notice(kind, text) { $('#notices').append(h('div', {class: 'notice ' + kind}, rich(cap(text)))); }
const ALGO = {starting: 'Starting', astar: 'Restricted A*', exact: 'Exact A*', hill: 'Hill climbing', bnb: 'DFS branch & bound', bnb_draw: 'DFS branch & bound: drawing its first visits'};
function showProgress(st) {
  const p = st.progress || {};
  let algo = ALGO[p.algorithm] || 'Running';
  if (p.runs && p.runs_done < p.runs && p.algorithm !== 'bnb') algo = 'Restricted A* + hill climbing';
  algo = (st.stopping ? 'Stopping · ' : '') + algo;
  $('#progress').replaceChildren(h('div', {class: 'prog-head'}, h('b', {}, algo), h('span', {class: 'num'}, `${fmt(st.elapsed, 1)} s`)), h('div', {class: 'bar'}, h('i')));
  $('#live').replaceChildren(h('div', {class: 'live'},
    h('div', {class: 'live-h'}, h('span', {class: 'status'}, 'Running'), h('b', {}, algo)),
    stats([[`${fmt(st.elapsed, 1)} s`, 'Elapsed'],
      p.runs ? [`${p.runs_done || 0} of ${p.runs}`, 'Starting partitions done'] : null,
      p.best != null ? [fmt(p.best, 3), 'Best cost so far'] : null,
      p.ub != null ? [fmt(p.ub, 3), '$UB$ in DFS-BB'] : null,
      p.expanded != null ? [int(p.expanded), 'DFS-BB nodes expanded'] : null]),
    h('div', {class: 'bar'}, h('i')),
    state.data ? h('p', {class: 'note'}, 'The results below are from the previous run; they are replaced when this run ends.') : null));
}
// While a run is in progress the previous results are greyed out and cannot be used.
function setRunning(on) {
  const runbtn = $('#runbtn');
  runbtn.disabled = on; runbtn.textContent = on ? 'Running…' : 'Run'; runbtn.title = on ? BUSY : '';
  $('#stopbtn').disabled = !on;
  for (const el of [$('#tabs'), $('#panel')]) { el.classList.toggle('stale', on); el.inert = on; }
  if (on) hideTip();
  if (!on) { $('#progress').innerHTML = ''; $('#live').innerHTML = ''; }
}
// Each run polls its own job id; a refused run (409) never touches the job that is running.
async function run() {
  if (state.job) return;
  $('#notices').innerHTML = '';
  let job;
  try {
    if (F.students.value === 'upload' && !state.upload) throw new Error('Choose a CSV file first');
    const r = await fetch('/api/run', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(readForm())});
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || `HTTP ${r.status}`);
    job = d.job;
  } catch (e) { notice('err', e.message); return; }
  state.job = job; setRunning(true); stopPlayers();
  $('#side').classList.remove('open');
  showProgress({progress: {}, elapsed: 0});
  try {
    while (true) {
      const r = await getRetry('/api/status?job=' + job), st = await r.json();
      if (!r.ok || !st.state) throw new Error(st.error || `HTTP ${r.status}`);
      if (st.state === 'error') throw new Error(st.error);
      if (st.state === 'done') { render(st.result); break; }
      showProgress(st);
      await sleep(400);
    }
  } catch (e) { notice('err', e.message); }
  finally { if (state.job === job) { state.job = null; setRunning(false); } }
}
async function stop() {
  const job = state.job;
  if (!job) return;
  $('#stopbtn').disabled = true;
  await fetch('/api/stop?job=' + job, {method: 'POST'});
}
function render(d) {
  state.data = d; state.start = null;
  (d.warnings || []).slice(0, 4).forEach(w => notice('warn', w));
  if (d.stopped) notice('info', d.rows ? 'Stopped: showing the best partition found so far (not proven optimal).' : 'Stopped before any partition was found. The search tree so far is shown.');
  else if (!d.rows) notice('err', noPartition(d));
  buildTabs();
  const first = HASH.tab, btn = first && $('#tab-' + first); HASH.tab = null;
  showTab(btn && !btn.disabled ? first : d.rows ? 'results' : (d.stages.astar ? 'astar' : 'bnb'));
  if (HELP[HASH.help]) { HELP[HASH.help](); HASH.help = null; }
}

// Why a run that was not stopped ended without a partition, and what to change.
function noPartition(d) {
  const tree = ' The search tree is still shown.';
  if (d.method === 'astar') return d.result.status === 'limit' ? `Exact A* did not finish within the safety time limit (${fw(d.search.safety_time)} s). Use the pipeline for this cohort.` + tree
    : 'No valid partition exists with these settings: exact A* tried every possibility. Relax the group size or the common free slots.' + tree;
  const runs = d.runs || [], late = runs.some(x => x.astar_status === 'limit'), budget = runs.some(x => x.astar_status === 'budget');
  if (late) return `The safety time limit (${fw(d.search.safety_time)} s) was reached before any start found a partition. Try a larger $ω$ (greedier and faster).` + tree;
  if (budget) return `No start found a partition within ${int(d.search.astar_expansions)} expansions. Try a larger expansion budget or a larger $ω$ (greedier and faster).` + tree;
  return 'Restricted A* found no partition: every branch kept by Top-$M$ ended with students left over who cannot form valid groups. Try a larger $M$ or another $ω$, or relax the group size or the common free slots.' + tree;
}

// --------------------------------------------------------------------- tabs
const TABS = [['results', 'Results'], ['students', 'Students'], ['astar', 'Restricted A*'], ['hill', 'Hill climbing'], ['bnb', 'DFS branch & bound'], ['heuristic', 'Heuristic']];
function buildTabs() {
  const d = state.data, st = d.stages, ok = {results: !!d.rows, students: true, astar: !!(st.astar && st.astar.trace),
    hill: !!(st.hill && st.hill.trace), bnb: !!st.bnb, heuristic: !!d.heuristic_path};
  $('#tabs').replaceChildren(...TABS.map(([id, t]) => h('button', {id: 'tab-' + id, disabled: !ok[id], onclick: () => showTab(id)}, id === 'astar' && d.method === 'astar' ? 'Exact A*' : t)));
}
function showTab(id) {
  stopPlayers(); state.tab = id;
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.id === 'tab-' + id));
  const panel = $('#panel'); panel.innerHTML = '';
  ({results: renderResults, students: renderStudents, astar: renderAstar, hill: renderHill, bnb: renderBnb, heuristic: renderHeuristic})[id](panel);
}

// ---------------------------------------------------------- starting partitions
// The R_HC starts are restricted-A* runs with different ω; hill climbing improves each one. The views
// show the start that led to the final partition; a selector shows the others (labelled by ω only).
// The searches of the start shown first come inside the "astar" and "hill" stages; the others are loaded
// from the server (GET /api/trace) only when they are chosen.
const bestRun = () => { const st = state.data.stages; return st.hill ? st.hill.extra.best_run : (st.astar && st.astar.extra.best_run); };
const startsOf = () => (state.data.runs || []).filter(x => x.traced);
const shownRun = () => bestRun() ?? 0;              // the start inside the stages (run 0 if no start found a partition)
function chosenStart() {
  const runs = startsOf(), id = state.start ?? shownRun(), x = runs.find(r => r.run === id) || null;
  if (x && !x.astar_trace && x.run === shownRun()) {                    // the start shown first
    const st = state.data.stages;
    x.astar_trace = st.astar.trace; x.hill_trace = st.hill ? st.hill.trace : null;
  }
  return x;
}
async function loadStart(x) {
  if (x.astar_trace) return;
  const r = await getRetry(`/api/trace?job=${state.data.job}&run=${x.run}`);
  if (!r.ok) throw new Error('The searches of this start are no longer on the server: run again to see them.');
  Object.assign(x, await r.json());
}
function omegaRange(runs) { const ws = runs.map(x => x.omega); return `$ω$ from ${fw(Math.min(...ws))} to ${fw(Math.max(...ws))}`; }
const NO_START = {stopped: ' (stopped)', limit: ' (no partition in time)', no_solution: ' (no partition: dead end)'};
function startPicker(needHill, cur) {
  const runs = startsOf(), best = bestRun();
  if (runs.length < 2 || !cur) return null;
  const sel = h('select', {'aria-label': 'Starting partition', onchange: async () => {
    const x = runs.find(r => r.run === Number(sel.value));
    sel.disabled = true;
    try { await loadStart(x); state.start = x.run; } catch (e) { notice('err', e.message); }
    showTab(state.tab);
  }},
  [...runs].sort((a, b) => a.omega - b.omega).map(x => h('option', {value: x.run, selected: x.run === cur.run, disabled: needHill && x.astar_cost == null},
    `ω = ${fw(x.omega)}` + (x.run === best ? ' (led to the final partition)' : '') + (x.astar_cost == null ? NO_START[x.astar_status] || ' (no partition)' : ''))));
  return h('label', {class: 'start-pick'}, 'Start ', sel);
}
function startTitle(x, runs) {
  if (runs.length < 2) return `$ω = ${fw(x.omega)}$`;
  const all = `${runs.length} starts, ${omegaRange(runs)}`, best = runs.find(r => r.run === bestRun());
  if (!best) return `$ω = ${fw(x.omega)}$, one of ${all}; no start found a partition`;
  return x.run === best.run ? `$ω = ${fw(x.omega)}$, the start that led to the final partition (${all})`
    : `$ω = ${fw(x.omega)}$, another start (${all}; the final partition came from $ω = ${fw(best.omega)}$)`;
}

// ------------------------------------------------------------------ results
function sizePattern(rows) {
  const c = {}; rows.forEach(r => { c[r.size] = (c[r.size] || 0) + 1; });
  return Object.keys(c).sort().map(k => `${c[k]} × ${k}`).join(' + ');
}
function checklist(v, p) {
  const row = (label, ok, value) => [h('dt', {}, rich(label)), h('dd', {class: ok ? 'ok' : 'bad'}, value)];
  return h('div', {class: 'fig'}, h('div', {class: 'l'}, 'Hard constraints'), h('dl', {class: 'checks'},
    row('Students assigned exactly once', v.assigned_once === v.students, `${v.assigned_once}/${v.students}`),
    row(p.A === p.B ? `Groups with ${p.A} students` : `Groups with ${p.A}–${p.B} students`, v.size_ok === v.groups, `${v.size_ok}/${v.groups}`),
    row(`Groups sharing ≥ ${pl(p.alpha, 'free slot')}`, v.slots_ok === v.groups, `${v.slots_ok}/${v.groups}`),
    row('Violations', v.violations === 0, String(v.violations))));
}
function renderResults(panel) {
  const d = state.data, r = d.result, st = d.stages, b = d.baseline, errs = d.hard_errors || [];
  const stat = r.optimal ? status('Proven optimal', 'ok') : d.stopped ? status('Stopped by the user', 'warn') : st.bnb ? status('Best found, not proven optimal', 'warn') : status('No optimality guarantee');
  const maxGroup = d.terms.reduce((a, t) => a + (d.params['w_' + t] || 0), 0);     // every penalty is at most 1
  panel.append(figures([['Total cost $C(𝒫)$ · Lower is better', fmt(r.cost, 3),
    [stat, h('div', {class: 'range-note'}, maxGroup > 0 ? `0 means every criterion is met in every group; one group costs at most ${+maxGroup.toFixed(2)}.` : 'All weights are 0, so every partition costs 0.')]],
    ['Groups', `${d.rows.length}`, `${sizePattern(d.rows)} · ${pl(d.students.length, 'student')}`],
    ['Total time', secs(r.total_seconds)],
    d.validation ? checklist(d.validation, d.params) : null]));
  if (errs.length) notice('err', 'Hard constraints violated: ' + errs.join('; '));
  // one block per algorithm; restricted A* and hill climbing are the start that led to the final partition
  const blocks = [], runs = d.runs || [];
  const algo = (n, title, value, rows) => h('div', {class: 'algo'}, h('div', {class: 'n'}, n), h('h3', {}, title), h('div', {class: 'v'}, value),
    h('dl', {}, rows.map(([k, v]) => [h('dt', {}, rich(k)), h('dd', {}, v)])));
  if (st.astar) {
    const ex = st.astar.extra;
    blocks.push(algo('1', d.method === 'astar' ? 'Exact A*' : 'Restricted A*', fmt(st.astar.cost, 3), [
      ['$ω$ / $M$', `${fw(ex.omega)} / ${ex.top_m ?? 'all'}`],
      ['Expansions', int(st.astar.expanded)],
      ['Time', secs(st.astar.seconds, 2)],
      runs.length ? ['Starts with a partition', `${runs.filter(x => x.astar_cost != null).length} of ${runs.length}`] : ['Result', st.astar.optimal ? status('Optimal', 'ok') : cap(st.astar.status)]]));
  }
  if (st.hill) {
    const ex = st.hill.extra;
    blocks.push(algo('2', 'Hill climbing', fmt(st.hill.cost, 3), [['Start used', rich(`$ω = ${fw(ex.omega)}$`)], ['Swaps applied', int(ex.iterations)],
      ['Time', secs(ex.run_seconds, 2)], ['Starts', ex.starts === 1 ? '1 start' : ex.distinct_starts === 1 ? `${int(ex.starts)} starts gave the same partition`
        : `${int(ex.starts)} starts gave ${int(ex.distinct_starts)} different partitions`]]));
  }
  if (st.bnb) blocks.push(algo('3', 'DFS branch & bound', fmt(st.bnb.cost, 3), [
    ['Result', st.bnb.optimal ? status('Proven optimal', 'ok') : status(st.bnb.status === 'limit' ? 'Time limit' : cap(st.bnb.status), 'warn')],
    ['Improved $UB$', st.bnb.extra.improved ? `Yes (from ${fmt(st.bnb.extra.start_ub, 3)})` : 'No'],
    ['Expanded', int(st.bnb.expanded)], ['Time', secs(st.bnb.seconds, 2)]]));
  panel.append(h('div', {class: 'algos'}, blocks));
  // groupify against random, cost by term
  const tot = {}; d.terms.forEach(t => { tot[t] = d.rows.reduce((a, g) => a + g.terms[t], 0); });
  panel.append(h('div', {class: 'grid2'},
    section('Groupify against random assignment', {},
      note('Each bar is a total cost $C(𝒫)$: the weighted penalties of all groups added up (lower is better).'),
      note(`Random assignment shuffles the students and cuts them into groups of valid size, ${int(b.trials)} times. ${Math.round(b.share_groups_that_cannot_meet * 100)} % of these random groups share no free slot, which Groupify never allows. To give them a cost anyway, the availability penalty ${availFormula(d.params)} is applied as it is: ${availNoSlot(d.params)} for a group with no shared slot, instead of at most 1.`),
      hbars([{label: 'Random (mean ± sd)', v: b.mean_cost, err: b.stdev_cost, color: css('--t-frontier')}, {label: 'Random (best draw)', v: b.best_cost, color: css('--t-frontier')}, {label: 'Groupify', v: r.cost, color: css('--accent')}])),
    section('Where the cost comes from', {},
      h('div', {class: 'stack'}, d.terms.filter(t => tot[t] > 1e-9).map(t => h('div', {style: {width: (tot[t] / r.cost * 100) + '%', background: TERM[t].color}, title: `${TERM[t].label}: ${fmt(tot[t])}`}))),
      h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, 'Criterion'), h('th', {class: 'num'}, 'Weight'), h('th', {class: 'num'}, 'Cost'), h('th', {class: 'num'}, 'Share'))),
        h('tbody', {}, d.terms.map(t => h('tr', {}, h('td', {}, h('span', {class: 'dot', style: {background: TERM[t].color}}), TERM[t].label),
          h('td', {class: 'num'}, fmt(d.params['w_' + t], 1)), h('td', {class: 'num'}, fmt(tot[t])), h('td', {class: 'num'}, r.cost > 0 ? fmt(tot[t] / r.cost * 100, 0) + ' %' : '–'))))))));
  const dl = d.assignment_csv ? h('button', {class: 'btn small', onclick: () => download('assignment.csv', d.assignment_csv)}, 'Download groups (CSV)') : null;
  panel.append(section('Groups', {aside: dl},
    bgLegend(),
    keyList([['Chip colour', 'Academic background (hover a chip for the profile)'], ['Week grid', 'Grey: free for some members; accent: free for the whole group'],
      ['Bars', 'Weighted penalty of each criterion (a full bar is its weight)']]),
    h('div', {class: 'groups'}, d.rows.map(g => groupCard(g.group, g.members, {cost: g.cost, terms: g.terms})))));
  if (runs.length > 1) {
    const best = bestRun();
    panel.append(h('details', {class: 'sec'}, h('summary', {}, `The ${runs.length} starting partitions`),
      note('Restricted A* with different $ω$ gives different starting partitions; hill climbing then improves each one. The final partition comes from the marked start.'),
      h('table', {}, h('thead', {}, h('tr', {}, ['$ω$', 'Restricted A* cost', 'Groups', 'Expansions', 'Time', 'After hill climbing', 'Swaps', ''].map((t, i) => h('th', {class: i && i < 7 ? 'num' : ''}, rich(t))))),
        h('tbody', {}, [...runs].sort((a, c) => a.omega - c.omega).map(x => h('tr', {}, h('td', {class: 'num-l'}, fw(x.omega)), h('td', {class: 'num'}, fmt(x.astar_cost, 3)),
          h('td', {class: 'num'}, x.astar_groups || '–'), h('td', {class: 'num'}, int(x.astar_expanded)), h('td', {class: 'num'}, secs(x.astar_seconds, 2)),
          h('td', {class: 'num'}, fmt(x.hill_cost, 3)), h('td', {class: 'num'}, x.hill_iterations), h('td', {}, x.run === best ? status('Final partition', 'ok') : '')))))));
  }
}

// ---------------------------------------------------------------- students
function renderStudents(panel) {
  const d = state.data, st = d.students, rho = d.rho ?? d.params.rho, slots = st.map(s => s.slots.length);
  const count = f => st.filter(f).length, a = d.first_anchor;
  panel.append(section('Students', {},
    stats([[st.length, 'Students'], [count(s => s.technical), 'Technical'], [count(s => s.speaking >= rho), `Confident speakers ($ρ ≥ ${rho}$)`],
      [count(s => s.prefers_lead), 'Prefer to lead'], [count(s => s.can_lead), 'Can lead'],
      [`${Math.min(...slots)}–${Math.max(...slots)}`, 'Free slots per student (min–max)']]),
    a ? h('p', {class: 'lead'}, h('b', {}, 'First anchor: '), `${sid(a.student)} — ` +
      (a.rule === 'peers' ? `fewest compatible partners (${a.peers}), ${pl(a.slots, 'free slot')}` : `fewest free slots (${a.slots}), ${pl(a.peers, 'compatible partner')}`) +
      '. Every search builds the first group around this student.') : null,
    h('div', {class: 'grid2'},
      barList('Backgrounds', d.backgrounds.map((name, k) => ({name, n: count(s => s.background === k), color: BG_COLORS[k % BG_COLORS.length]}))),
      barList('Interests', d.interests.map(name => ({name, n: count(s => s.interests.includes(name))})).sort((x, y) => y.n - x.n)))));
  panel.append(section('All students', {aside: bgLegend()},
    h('div', {class: 'scroll'}, h('table', {},
      h('thead', {}, h('tr', {}, ['Student', 'Background', 'Technical', 'Speaking', 'Leadership', 'Reserved–outgoing', 'Creative–analytical', 'Interests', 'Free slots', 'Week'].map((t, k) => h('th', {class: [3, 5, 6, 8].includes(k) ? 'num' : ''}, t)))),
      h('tbody', {}, st.map(s => h('tr', {}, h('td', {}, chip(s.i)), h('td', {}, s.background_name), h('td', {}, s.technical ? 'Yes' : '–'), h('td', {class: 'num'}, s.speaking),
        h('td', {}, s.prefers_lead ? 'Prefers to lead' : s.can_lead ? 'Comfortable' : '–'), h('td', {class: 'num'}, s.reserved_outgoing), h('td', {class: 'num'}, s.creative_analytical),
        h('td', {}, s.interests.join(', ')), h('td', {class: 'num'}, s.slots.length), h('td', {}, weekGrid([s.i])))))))));
}

// ---------------------------------------------------------------- A* replay
function chipsOf(G) { return h('div', {class: 'chips'}, G.map(i => chip(i))); }
// What happened to node n, as far as the trace knows at step `cur` of the drawing. The trace records, for every drawn
// node, whether it was expanded later in the run (xl) or dropped (drop), so nothing is guessed about the undrawn part.
function astarWhy(n, T, cur, omega) {
  const E = T.expansions.length, N = T.total_expansions, after = 'after the drawing stops, so its children are not drawn';
  const late = n.late ? (n._after ? ' It was reached after the drawing stops (dashed).' : ' It is not among the children drawn for its parent (dashed).') : '';
  if (n.d === 0 && n.x === 0) return 'Root: every student is still without a group. It is expanded first.';
  if (n.d === 0 && n.x === null) return n.h == null ? 'Root: $H = ∞$, so no valid partition exists and nothing is expanded.' : 'Root: every student is still without a group. The search stopped before expanding it.';
  if (n.n === 0) return `Goal: no student left ($R = ∅$). This complete partition costs $C = g = ${fmt(n.g, 3)}$.` + late +
    (T.goal_after != null ? ` It was taken from the frontier after ${pl(T.goal_after, 'expansion')}.` : '');
  if (n.x !== null && n.x < cur) return `Expanded at step ${n.x + 1}: at that moment it had the lowest $f_ω = ${fmt(n.g, 2)} + ${fw(omega)}·${fmt(n.h, 2)} = ${fmt(n.f, 2)}$ in the frontier.`;
  if (n.x !== null) return `In the frontier at this step; it is expanded at step ${n.x + 1}.`;
  if (n.xl != null) return `Expanded at expansion ${int(n.xl + 1)} of ${int(N)}, ${after}.` + late;
  if (n.drop != null) return `Dropped after ${pl(n.drop, 'expansion')}: a cheaper path to the same set $R$ was found, so this copy was discarded when it was taken from the frontier.`;
  if (cur < E) return `Waiting in the frontier: $f_ω = ${fmt(n.f, 2)}$ has not been the lowest so far.`;
  return T.goal_after != null ? `Never expanded: until the goal was taken (after ${pl(T.goal_after, 'expansion')}), its $f_ω = ${fmt(n.f, 2)}$ was never the lowest in the frontier.`
    : `Never expanded: the search stopped after ${pl(N, 'expansion')} without reaching it.`;
}
function astarTip(n, T, cur, omega, title = true) {
  return h('div', {}, title ? h('b', {}, n.G.length ? `Group closed: ${n.G.map(sid).join(', ')}` : 'Root') : null,
    h('dl', {}, h('dt', {}, rich('Students left $|R|$')), h('dd', {}, n.n), h('dt', {}, M('c(G)')), h('dd', {}, fmt(n.c, 3)), h('dt', {}, M('g')), h('dd', {}, fmt(n.g, 3)),
      h('dt', {}, M('H')), h('dd', {}, fmt(n.h, 3)), h('dt', {}, rich(`$f_ω$ ($ω = ${fw(omega)}$)`)), h('dd', {}, fmt(n.f, 3))),
    h('div', {class: 'why'}, rich(astarWhy(n, T, cur, omega))));
}
function renderAstar(panel) {
  const D = state.data, exact = D.method === 'astar', runs = startsOf(), x = exact ? null : chosenStart();
  const st = D.stages.astar, topM = st.extra.top_m;
  const v = x ? {T: x.astar_trace, omega: x.omega, expanded: x.astar_expanded, evaluated: x.astar_successors_evaluated, added: x.astar_added_to_frontier, cost: x.astar_cost, status: x.astar_status}
    : {T: st.trace, omega: st.extra.omega, expanded: st.expanded, evaluated: st.successors_evaluated, added: st.added_to_frontier, cost: st.cost, status: st.status};
  const beam = !exact && topM != null;
  const T = v.T, E = T.expansions.length, N = T.total_expansions, omega = v.omega;
  const byId = new Map(T.nodes.map(n => [n.id, n])), onPath = new Set(T.final_path);
  const title = exact ? 'Exact A* search tree' : 'Restricted A* search tree — ' + startTitle(x, runs);
  const ended = {limit: 'it hit its time limit', stopped: 'it was stopped',
    no_solution: exact ? 'the frontier was empty: no partition exists' : 'the frontier was empty: every branch kept by Top-$M$ was a dead end (a child it dropped might have led to a partition)'}[v.status] || 'it stopped';
  // nodes of the path that the drawn steps do not show: added to the frontier after the drawing stops, or not among the drawn children
  for (const n of T.nodes) if (n.late) { const p = byId.get(n.p); n._after = !(p && p.x !== null); }
  const lateOnPath = T.final_path.some(id => byId.get(id).late), lateAfter = T.final_path.some(id => byId.get(id)._after);
  panel.append(section(title, {help: HELP.astar, aside: exact ? null : startPicker(false, x)},
    note(`Nodes are sets $R$ of students without a group; edges are complete groups. ${exact ? 'With $ω = 1$ and every child kept, the first goal taken from the frontier is optimal.' : topM == null ? `$f_ω = g + ω·H$ with $ω = ${fw(omega)}$; every child is kept (no Top-$M$).` : `$f_ω = g + ω·H$ with $ω = ${fw(omega)}$; only the best $M = ${topM}$ children of each expansion are kept.`}`),
    stats([[int(v.expanded), 'Expansions'],
      [int(v.evaluated), 'Successors evaluated', `Valid successors scored with f_ω, summed over all expansions${beam ? ', before Top-M keeps the best M of each' : ''}. Successors with H = ∞ (the students left cannot form valid groups) are not counted.`],
      [int(v.added), 'States added to the frontier', `${beam ? 'The successors kept by Top-M that entered the frontier' : 'The successors that entered the frontier'}, summed over all expansions: a ${beam ? 'kept ' : ''}successor whose set R was already reached with a lower or equal g does not enter it again.`],
      [T.max_children, 'Children drawn per expansion (the best)'],
      [v.cost == null ? 'None' : fmt(v.cost, 3), 'Cost of the partition found']]),
    T.truncated ? note(`The drawing is truncated: it shows the first ${int(E)} of ${int(N)} expansions (at most ${int(T.max_nodes)} nodes). ` +
      (T.goal_after != null ? `The path to the partition found is drawn in full${lateAfter ? '; its dashed part was reached after the drawing stops' : lateOnPath ? '; its dashed nodes are not among the children drawn for their parent' : ''}.` : `The search found no partition: ${ended}.`))
      : (lateOnPath ? note('The path to the partition found is drawn in full; its dashed nodes are not among the children drawn for their parent.') : null)));
  const colorBy = h('select', {onchange: () => tree.redraw()}, [['status', 'Status'], ['f', 'f'], ['g', 'g'], ['h', 'H']].map(([val, t]) => h('option', {value: val}, t)));
  const front = h('input', {type: 'checkbox', checked: true, onchange: () => tree.redraw()}), follow = h('input', {type: 'checkbox', checked: small()});
  const host = h('div', {class: 'treewrap'}), side = h('div', {class: 'detail'}), say = h('div', {class: 'say'});
  let cur = 0;
  // the frontier size of every expansion of the run (downsampled by the server); a line marks where the drawing stops
  const fr = lineChart({series: [{name: 'Frontier size', color: css('--t-expanded'), points: T.frontier_series}], xlabel: 'Expansion', ylabel: 'States waiting',
    vlines: T.truncated ? [{x: E, label: `drawing stops (${int(E)})`, color: css('--muted')}] : []});
  const finale = () => {
    if (T.truncated) return [h('b', {}, ' The drawing stops here '), rich(`(expansion ${int(E)} of ${int(N)}); ` + (T.goal_after != null
      ? `the search continued until the goal was taken from the frontier after expansion ${int(T.goal_after)}: a complete partition with $C = ${fmt(v.cost, 3)}$ (green path${lateOnPath ? ', dashed where it was not drawn' : ''}).`
      : `the search continued until ${ended} after expansion ${int(N)}, without a partition.`))];
    if (v.cost != null) return [h('b', {}, ' Next, the goal is taken from the frontier: '), rich(`a complete partition with $C = ${fmt(v.cost, 3)}$ (green path).`)];
    return [h('b', {}, ' The search ends here: '), `${ended}.`];
  };
  const describe = step => {
    if (step === 0) return h('span', {}, h('b', {}, 'Start. '), rich(`The frontier holds only the root ($R$ = all ${D.students.length} students, $g = 0$, $H = ${fmt(byId.get(0).h, 2)}$).`), E === 0 ? finale() : null);
    const e = T.expansions[step - 1], n = byId.get(e.id);
    // children kept (all, or Top-M), and how many of them entered the frontier: a kept child whose set R was
    // already reached with a lower or equal g does not enter it again
    const enter = (k, of) => (k === of ? (of === 1 ? 'it enters the frontier' : 'all of them enter the frontier')
      : k === 0 ? `none enters the frontier: ${of === 1 ? 'its set $R$ was' : 'their sets $R$ were all'} already reached with a lower or equal $g$`
        : `${int(k)} ${k === 1 ? 'enters' : 'enter'} the frontier; ${of - k === 1 ? 'the other one was' : `the other ${int(of - k)} were`} already reached with a lower or equal $g$`);
    const succ = pl(e.successors, 'valid successor');
    const kids = e.successors === 0 ? 'It has no valid successor: the students left cannot form valid groups, so this branch is a dead end.'
      : exact || topM == null ? `It has ${succ}; ${enter(e.pushed, e.successors)}.`
        : e.successors <= topM ? `It has ${succ}, no more than $M = ${topM}$, so Top-$M$ keeps ${e.successors === 1 ? 'it' : 'them all'}; ${enter(e.pushed, e.successors)}.`
          : `It has ${succ}; Top-$M$ keeps the ${topM} with the lowest $f_ω$, and ${enter(e.pushed, topM)}.`;
    return h('span', {}, h('b', {}, `Step ${step}: expand `), n.G.length ? `the state after closing {${n.G.map(sid).join(', ')}}` : 'the root',
      rich(` because it has the lowest $f_ω = ${fmt(n.g, 2)} + ${fw(omega)}·${fmt(n.h, 2)} = ${fmt(n.f, 2)}$ in the frontier. ${kids} The frontier now holds ${pl(e.frontier, 'state')}.`),
      step === E ? finale() : null);
  };
  const player = Player(E, step => {
    cur = step; tree.redraw(); fr.setMarker(Math.max(step, 1));
    say.replaceChildren(describe(step));
    const n = step > 0 ? byId.get(T.expansions[step - 1].id) : byId.get(0);
    side.replaceChildren(h('b', {}, step > 0 ? `Node expanded at step ${step}` : 'Root'), n.G.length ? chipsOf(n.G) : '', astarTip(n, T, cur, omega, false));
    if (follow.checked && n) tree.centerOn(n);
  }, {speed: small() ? 1 : 15});
  // "Partition found": the last step (where the green path is drawn), at a readable zoom
  const foundBtn = h('button', {class: 'btn', disabled: !T.final_path.length,
    title: T.final_path.length ? 'Show the whole path from the root to the partition found' : 'This search found no partition',
    onclick: () => {
      follow.checked = false; player.set(E);
      // centre where the solid path turns dashed (the dashed continuation then runs to the right); else the whole path
      const drawn = T.final_path.map(id => byId.get(id)).filter(n => !n.late);
      tree.show(T.final_path, drawn.length < T.final_path.length ? drawn[drawn.length - 1] : null);
    }}, 'Partition found');
  const keys = [[css('--t-expanded'), 'Expanded'], [css('--t-frontier'), 'In the frontier'], [css('--t-current'), 'Expanded at this step'], [css('--t-path'), 'Path to the partition found']];
  panel.append(h('section', {class: 'sec'},
    h('div', {class: 'tools'}, h('label', {}, 'Colour by', colorBy), h('label', {}, front, 'Show frontier'), h('label', {}, follow, 'Follow current'), foundBtn),
    player.el, say, legend(keys),
    lateOnPath ? note('Dashed: part of the path that the drawn steps do not show.') : null,
    h('div', {class: 'split'}, host, side)),
  section(T.truncated ? `Frontier size — whole run (${int(N)} expansions; the drawing covers the first ${int(E)})` : 'Frontier size', {}, fr.el));
  const heat = (val, lo, hi) => `hsl(${190 - 170 * (hi > lo ? clamp((val - lo) / (hi - lo), 0, 1) : 0)},45%,45%)`;
  const range = k => [Math.min(...T.nodes.map(n => n[k])), Math.max(...T.nodes.map(n => n[k]))];
  const tree = new TreeView(host, {onSelect: n => side.replaceChildren(h('b', {}, n.G.length ? 'Selected node' : 'Root'), n.G.length ? chipsOf(n.G) : '', astarTip(n, T, cur, omega, false)),
    onHover: (n, px, py) => showTip(astarTip(n, T, cur, omega), px, py)});
  tree.styleFn = n => {
    if (n.s > cur) return null;
    const expanded = n.x !== null && n.x < cur, isCur = cur > 0 && T.expansions[cur - 1].id === n.id, onP = cur === E && onPath.has(n.id);
    if (!expanded && !front.checked && !isCur && !onP) return null;
    if (n.late && !onP) return null;
    const s = {fill: expanded ? css('--t-expanded') : css('--t-frontier'), r: expanded ? 5 : 3.5, z: expanded ? 1 : 0};
    if (colorBy.value !== 'status') { const [lo, hi] = range(colorBy.value); s.fill = heat(n[colorBy.value], lo, hi); }
    if (onP) Object.assign(s, {fill: css('--t-path'), r: 6.5, z: 2, edge: css('--t-path'), edgeW: 3, label: 'f = ' + fmt(n.f, 1)});
    if (onP && n.late) Object.assign(s, {hollow: true, dash: true});
    if (isCur) Object.assign(s, {fill: css('--t-current'), r: 8, z: 3, label: 'f = ' + fmt(n.f, 1)});
    return s;
  };
  tree.setTree(T.nodes);
  player.set(startStep(small() ? 0 : E));
}

// ------------------------------------------------------------- hill climbing
function renderHill(panel) {
  const D = state.data, runs = startsOf();
  let x = chosenStart();
  if (x && !x.hill_trace) x = runs.find(r => r.run === bestRun()) || null;   // that start found no partition
  const ev = (x && x.hill_trace ? x.hill_trace : D.stages.hill.trace).events, omega = x ? x.omega : D.stages.hill.extra.omega;
  const mv = m => m.map(y => `${sid(y.student)} (group ${y.from + 1} → ${y.to + 1})`).join(' ⇄ ');
  const say = e => {
    switch (e.type) {
      case 'start': return [h('b', {}, 'Start '), rich(`from the partition found by restricted A* with $ω = ${fw(omega)}$: $C = ${fmt(e.total, 3)}$.`)];
      case 'move': return [h('b', {}, e.kind === 'swap' ? 'Swap ' : 'Move '), mv(e.moved), rich(`: $ΔC = ${fmt(e.delta, 3)}$, the most negative of ${pl(e.feasible, `allowed ${e.kind === 'swap' ? 'swap' : 'move'}`)} (${e.improving === 1 ? '1 improves' : `${int(e.improving)} improve`} the cost). New total $C = ${fmt(e.total, 3)}$.`)];
      case 'kick': return [h('b', {}, 'Kick: '), `a random change, ${mv(e.moved)}, to leave the local optimum.`];
      case 'reset': return [h('b', {}, 'Restart: '), rich(`back to the best partition ($C = ${fmt(e.total, 3)}$).`)];
      default: return e.reason === 'I_max reached' ? [h('b', {}, 'Stop: '), rich(`$I_{max}$ swaps were applied. $C = ${fmt(e.total, 3)}$.`)]
        : [h('b', {}, 'Local optimum: '), rich(`none of the ${pl(e.feasible, 'allowed swap')} lowers the cost (all $ΔC ≥ 0$). $C = ${fmt(e.total, 3)}$.`)];
    }
  };
  const title = 'Hill climbing — ' + (x ? startTitle(x, runs) : `$ω = ${fw(omega)}$`);
  panel.append(section(title, {help: HELP.hill, aside: startPicker(true, x)},
    note('Best improvement over pairwise swaps: at each step every allowed swap is evaluated and the one with the most negative $ΔC$ is applied. Sizes never change, so the number of groups stays the same.')));
  const cards = h('div', {class: 'groups'}), sayBox = h('div', {class: 'say'}), list = h('div', {class: 'evlist'});
  const chart = lineChart({series: [{name: 'Total cost $C$', color: css('--accent'), points: ev.map((e, i) => [i, e.total]).filter(p => p[1] != null), dots: true, dotR: 2.4}], xlabel: 'Step', ylabel: '$C$', stepLine: true, fit: true});
  const rows = ev.map((e, i) => h('div', {onclick: () => player.set(i)}, h('span', {class: 'num'}, `${i}. `), say(e)));
  rows.forEach(r => list.append(r));
  let last = ev[0].groups;
  const player = Player(ev.length - 1, step => {
    const e = ev[step]; if (e.groups) last = e.groups;
    const moved = new Set((e.moved || []).map(m => m.student)), hot = new Set(e.groups_involved || []);
    cards.replaceChildren(...last.map((g, k) => groupCard(k + 1, g, {moved, hot: hot.has(k)})));
    sayBox.replaceChildren(h('span', {}, say(e)));
    chart.setMarker(step);
    rows.forEach((r, i) => r.classList.toggle('on', i === step));
    if (rows[step]) list.scrollTop = Math.max(0, rows[step].offsetTop - 90);
  }, {speed: small() ? 1 : 4});
  panel.append(h('section', {class: 'sec'}, player.el, sayBox, bgLegend(), cards),
    h('div', {class: 'grid2'}, section('Total cost over the climb', {}, chart.el), section('Steps', {}, list)));
  player.set(startStep(0));
}

// -------------------------------------------------------------- branch & bound
const BNB_COL = () => ({expanded: css('--t-expanded'), pruned_bound: css('--t-pruned'), pruned_seen: css('--t-seen'), goal_improved: css('--t-goal'), goal: css('--t-goal-old'), open: css('--t-frontier')});
function bnbWhy(n) {
  const cmp = `g + H = ${fmt(n.g, 3)} + ${fmt(n.h, 3)} = ${fmt(n.h == null ? null : n.g + n.h, 3)}`;
  const kids = n.k == null ? '' : n.k === 0 ? ' None of its children can beat $UB$: for each one, $g + c(G) ≥ UB$ already (or the students left could not form valid groups), so they are discarded before they are scored.'
    : ` ${n.k === 1 ? 'One child' : `${int(n.k)} children`} can still beat $UB$ ($g + c(G) < UB$); they are tried in order of $c(G) + H$.`;
  switch (n.st) {
    case 'expanded': return (n.d === 0 ? `Root: $H = ${fmt(n.h, 3)} < UB = ${fmt(n.U, 3)}$, so the search starts here.` : `Expanded: $${cmp} < UB = ${fmt(n.U, 3)}$, so a better partition may lie below.`) + kids;
    case 'pruned_bound': return `Pruned by the bound: $${cmp} ≥ UB = ${fmt(n.U, 3)}$. Even the optimistic estimate cannot beat the best partition found, so the whole subtree is skipped.` + (n.cut ? ` Its ${n.cut === 1 ? 'later sibling has' : `${int(n.cut)} later siblings have`} an even larger $c(G) + H$, so ${n.cut === 1 ? 'it is' : 'they are'} pruned too without being tried (early break).` : '');
    case 'pruned_seen': return 'Already seen: the same set of students without a group was already searched from a path with a lower or equal $g$.';
    case 'goal_improved': return `Complete partition with $C = ${fmt(n.g, 3)} < UB = ${fmt(n.U, 3)}$: it becomes the best partition and $UB ← ${fmt(n.g, 3)}$.`;
    case 'goal': return `Complete partition with $C = ${fmt(n.g, 3)}$, not below $UB = ${fmt(n.U, 3)}$.`;
    default: return 'Being searched.';
  }
}
function bnbTip(n, title = true) {
  return h('div', {}, title ? h('b', {}, n.G.length ? `Group closed: ${n.G.map(sid).join(', ')}` : 'Root') : null,
    h('dl', {}, h('dt', {}, rich('Students left $|R|$')), h('dd', {}, n.n), h('dt', {}, M('c(G)')), h('dd', {}, fmt(n.c, 3)), h('dt', {}, M('g')), h('dd', {}, fmt(n.g, 3)),
      h('dt', {}, M('H')), h('dd', {}, fmt(n.h, 3)), h('dt', {}, M('g + H')), h('dd', {}, n.h == null ? '–' : fmt(n.g + n.h, 3)), h('dt', {}, rich('$UB$ at that time')), h('dd', {}, fmt(n.U, 3))),
    h('div', {class: 'why'}, rich(bnbWhy(n))));
}
// Counters of the whole run (all processes), in the same categories as the depth chart. "Pruned by the
// bound" also counts the siblings cut by the early break, which are never visited: the note says how
// the counters relate to the visited nodes.
function bnbCounters(ex) {
  const cut = ex.cut_by_break || 0, sum = ex.expanded + ex.pruned_bound + cut + ex.pruned_seen + ex.goals;
  const how = cut ? `“Pruned by the bound” includes ${int(cut)} children cut by the early break without being visited. Visited nodes: ${int(ex.visits)}; with the ${int(cut)} cut children, the four counters add up to ${int(sum)}.`
    : `Visited nodes: ${int(ex.visits)}, the sum of the four counters.`;
  return [stats([[int(ex.expanded), 'Expanded'],
    [int(ex.pruned_bound + ex.cut_by_break), 'Pruned by the bound', `${int(ex.pruned_bound)} failed the test g + H ≥ UB + ${int(ex.cut_by_break)} later siblings pruned by the early break without being tried (their c(G) + H is even larger). Children whose own cost already reaches UB (g + c(G) ≥ UB) are discarded before they are scored and are not counted.`],
    [int(ex.pruned_seen), 'Already seen', 'The same set R was already searched from a path with a lower or equal g (transposition table)'],
    [int(ex.goals), 'Complete partitions reached']]), note(how)];
}
function depthChart(rows) {
  const col = BNB_COL(), data = rows.map(r => ({...r, pruned: r.pruned_bound + r.cut})), names = ['Expanded', 'Pruned by the bound', 'Already seen', 'Complete partitions'];
  const tip = (r, j, v) => `Level ${r.depth} · ${names[j]}: ${int(v)}` + (j === 1 && r.cut ? ` (${int(r.pruned_bound)} failed the bound test, ${int(r.cut)} cut by the early break without being visited)` : '');
  return groupedBars(data, ['expanded', 'pruned', 'pruned_seen', 'goals'], [col.expanded, col.pruned_bound, col.pruned_seen, col.goal_improved], names, {xlabel: 'Level = groups closed (the root is level 0)', tip});
}
// Levels of the tree (one per group), the deepest level reached, and the first level with pruning.
function depthTakeaway(rows, st) {
  const D = state.data, p = D.params, n = D.students.length;
  const kmin = p.K ?? Math.ceil(n / p.B), kmax = p.K ?? Math.floor(n / p.A), best = (st.groups || []).length;
  const levels = kmin === kmax ? `The tree has ${kmin} levels, one per group.`
    : `The tree has one level per group: a partition of these ${n} students has ${kmin} to ${kmax} groups${best ? ` (the best one found has ${best})` : ''}.`;
  const pr = rows.filter(r => r.pruned_bound + r.cut > 0);
  if (pr.length && pr[0].depth === 0) return `${levels} The root itself was pruned: the start partition is already optimal.`;
  const deepest = Math.max(0, ...rows.map(r => r.depth));
  const reached = st.optimal ? `The search finished; its deepest level was ${deepest}.`
    : `${st.status === 'stopped' ? 'Before it was stopped' : 'Within the time limit'}, the search reached level ${deepest}.`;
  // share of a level's nodes pruned by the bound (the cut siblings included, as in the counters)
  const share = r => (r.pruned_bound + r.cut) / Math.max(1, r.expanded + r.pruned_bound + r.cut + r.pruned_seen + r.goals);
  const pct = r => (share(r) < 0.01 ? '< 1 %' : `${Math.round(share(r) * 100)} %`);
  const first = pr[0], big = first && rows.find(r => r.depth > first.depth && share(r) >= 0.1 && share(first) < 0.1);
  const prune = !first ? 'No node was pruned by the bound.'
    : `Pruning appears ${first.depth <= 1 ? 'from' : 'only from'} level ${first.depth} (${pct(first)} of the nodes there)` + (big ? ` and becomes large at level ${big.depth} (${pct(big)})` : '')
      + (first.depth <= 1 ? '.' : ', because near the root $H$ is small compared with the cost still to pay, so $g + H$ stays below $UB$.');
  return `${levels} ${reached} ${prune}`;
}
function renderBnb(panel) {
  const D = state.data, st = D.stages.bnb, T = st.trace, ex = st.extra, N = T.nodes, V = N.length, col = BNB_COL();
  const ended = st.optimal ? 'The search finished: the best partition is proven optimal.' : st.status === 'stopped' ? 'The search was stopped: the best partition is not proven optimal.'
    : 'The search stopped at its time limit: the best partition is not proven optimal.';
  const intro = `$UB$ starts at ${fmt(ex.start_ub, 3)}${ex.start_ub == null ? ' (no partition yet: ∞)' : ' (the hill-climbing cost)'}. ` + ended;
  // what the drawing covers: the run itself (one process), or a separate one-process pass beside a parallel run
  const total = ex.visits, pass = T.drawing === 'pass';
  const later = pass ? [] : T.incumbents.filter(i => i.visited > V);
  const cover = pass ? `The drawing shows the first ${int(V)} of ${int(total)} visits, in depth-first order; the full search was split across ${pl(ex.workers, 'process', 'processes')}. It comes from a one-process pass with the same starting $UB$; the counters and the chart below cover the whole run.`
    : T.truncated ? `The drawing is truncated: it shows the first ${int(V)} of ${int(total)} visits, in depth-first order; the counters and the chart below cover the whole run.`
      + (later.length ? ` $UB$ improved at ${later.length === 1 ? 'visit' : 'visits'} ${later.map(i => int(i.visited)).join(' and ')}, after the drawn part.` : '')
      : V === 1 ? 'The only visit (the root) is drawn.' : `All ${int(V)} visits are drawn.`;
  panel.append(section('DFS branch & bound', {help: HELP.bnb}, note(intro), bnbCounters(ex), note(cover)));
  const host = h('div', {class: 'treewrap'}), side = h('div', {class: 'detail'}), say = h('div', {class: 'say'});
  let cur = 0; const byId = new Map(N.map(n => [n.id, n])), follow = h('input', {type: 'checkbox', checked: true});
  const startSay = () => h('span', {}, h('b', {}, 'Start. '), rich(`$UB = ${fmt(ex.start_ub, 3)}$; the root holds every student. Press ▶ to start the depth-first search.`));
  const player = Player(V, step => {
    cur = step; tree.redraw();
    const n = step > 0 ? N[step - 1] : null;
    say.replaceChildren(n ? h('span', {}, h('b', {}, `Visit ${int(step)}: `), rich(bnbWhy(n)),
      step === V && V < total ? h('b', {}, ` The drawing stops here (visit ${int(V)} of ${int(total)}).`) : null) : startSay());
    side.replaceChildren(...(n ? [h('b', {}, n.G.length ? `Visit ${int(step)}` : `Visit ${int(step)}: root`), n.G.length ? chipsOf(n.G) : '', bnbTip(n, false)] : [note('Press ▶ to start, or hover a node.')]));
    if (follow.checked && n) tree.centerOn(byId.get(n.id));
  }, {speed: small() ? 1 : 15});
  // "Partition found": the best complete partition in the drawing (the last one that lowered UB; else the
  // cheapest one that did not), shown at its visit: its path from the root if it fits, else centred on it
  const goals = N.filter(n => n.st === 'goal_improved');
  const best = goals.length ? goals[goals.length - 1] : N.filter(n => n.st === 'goal').sort((a, b) => a.g - b.g)[0];
  const pathTo = n => { const ids = []; for (let x = n; x; x = byId.get(x.p)) ids.unshift(x.id); return ids; };
  const foundBtn = h('button', {class: 'btn', disabled: !best,
    title: best ? `Go to visit ${int(best.id + 1)}: the best complete partition in the drawing (C = ${fmt(best.g, 3)})` : 'No complete partition in the drawn part',
    onclick: () => { follow.checked = false; player.set(best.id + 1); tree.show(pathTo(best)); }}, 'Partition found');
  panel.append(h('section', {class: 'sec'}, h('div', {class: 'tools'}, h('label', {}, follow, 'Follow current'), foundBtn),
    player.el, say,
    legend([[col.expanded, 'Expanded ($g + H < UB$)'], [col.pruned_bound, 'Pruned by the bound ($g + H ≥ UB$)'], [col.pruned_seen, 'Already seen'], [col.goal_improved, 'Partition, new $UB$'], [col.goal, 'Partition, not better']]),
    h('div', {class: 'split'}, host, side)),
  section('Nodes by level (whole run)', {}, depthChart(ex.by_depth), note(depthTakeaway(ex.by_depth, st))));
  // improvements of the best partition: in the run that is drawn, or (parallel run) as seen by the main process
  const imp = pass ? (ex.improvements || []) : T.incumbents.filter(i => i.visited > 0);
  panel.append(section('Improvements of the best partition', {},
    imp.length ? h('table', {}, h('thead', {}, h('tr', {}, [...(pass ? [] : ['After visits']), 'Cost (new $UB$)', 'Seconds'].map((t, i) => h('th', {class: i || pass ? 'num' : ''}, rich(t))))),
      h('tbody', {}, imp.map(i => h('tr', {}, pass ? null : h('td', {class: 'num-l'}, int(i.visited)), h('td', {class: 'num'}, fmt(i.cost, 3)), h('td', {class: 'num'}, fmt(i.seconds, 2))))))
      : note(`None: no complete partition cheaper than the start ($UB = ${fmt(ex.start_ub, 3)}$) was found.`)));
  const tree = new TreeView(host, {colW: 80, rowH: 13, kmin: 0.5, leafH: n => (n.st.startsWith('pruned') ? 6 : 13),
    onSelect: n => side.replaceChildren(h('b', {}, n.G.length ? 'Selected node' : 'Root'), n.G.length ? chipsOf(n.G) : '', bnbTip(n, false)), onHover: (n, px, py) => showTip(bnbTip(n), px, py)});
  const prunedEdge = css('--t-pruned-edge');
  tree.styleFn = n => {
    if (n.id >= Math.max(cur, 1)) return null;                       // step 0 shows the root, not yet visited
    if (cur === 0) return {fill: col.open, r: 6, ring: css('--t-current'), z: 3};
    const s = {fill: col[n.st] || col.open, r: n.st === 'goal_improved' ? 7 : n.st.startsWith('pruned') ? 3 : 4.5, z: n.st.startsWith('goal') ? 2 : 0, cross: n.st === 'pruned_bound'};
    if (n.id === cur - 1) Object.assign(s, {r: 8.5, ring: css('--t-current'), z: 3});
    if (n.st.startsWith('pruned')) s.edge = prunedEdge;
    return s;
  };
  tree.setTree(N);
  player.set(startStep(small() ? 0 : V));
}

// ------------------------------------------------------------------ heuristic
function renderHeuristic(panel) {
  const D = state.data, path = D.heuristic_path, root = path[0].parts, cost = D.result.cost;
  const names = ['technical', 'speaking', 'leadership', 'background', 'availability'];
  const row = (label, v, bold) => h('tr', {class: bold ? 'total' : ''}, h('td', {}, rich(label)), h('td', {class: 'num'}, v));
  panel.append(section('$H$ at the root (every student without a group)', {help: HELP.heuristic},
    note('$H$ never exceeds the true remaining cost (admissible). Restricted A* and DFS-BB both use it.'),
    note('$H_{count}$ adds five counting bounds and $S_{IP}$, the cheapest share of interests and personality. $S$ adds the cheapest share $c(G)/|G|$ of every remaining student over the valid groups it can join. $H = max(H_{count}, S)$.'),
    root ? h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, 'Term'), h('th', {class: 'num'}, 'At the root'))),
      h('tbody', {},
        names.map(k => row(`$h_{${TERM[k].sym}}$ · ${TERM[k].label}`, fmt(root[k], 3))),
        row('$S_{IP}$ · Cheapest share of interests and personality', fmt(root.S_IP, 3)),
        row('$H_{count}$ · Sum of the six terms', fmt(root.H_count, 3), true),
        row('$S$ · Cheapest share of every term', fmt(root.S, 3), true),
        row('$H = max(H_{count}, S)$', fmt(root.h, 3), true),
        row('Cost of the partition found', fmt(cost, 3)),
        row('$H$ at the root as a share of that cost', cost > 0 ? fmt(root.h / cost * 100, 0) + ' %' : '–'))) : note('$H = ∞$: no completion exists.')));
  const pts = k => path.filter(x => x.parts && x.parts[k] != null).map(x => [x.groups_closed, x.parts[k]]);
  const c = lineChart({series: [{name: 'Remaining cost of this partition', color: css('--t-goal'), points: path.map(x => [x.groups_closed, x.remaining_cost_of_this_solution]), dots: true},
    {name: '$H_{count}$', color: css('--t-expanded'), points: pts('H_count'), dots: true}, {name: '$S$', color: css('--t-seen'), points: pts('S'), dots: true}],
  xlabel: 'Groups closed along the partition found (anchor order)', ylabel: 'Cost'});
  panel.append(section('$H$ against the real remaining cost along the partition found', {},
    note('Both curves must stay below the remaining cost; $H$ is the higher of the two at every step. The gap is why DFS-BB cannot prune near the root: $g + H$ stays below $UB$ until several groups are closed.'), c.el));
}

// ----------------------------------------------------------------------- init
// Optional URL hash, e.g. #data=example&tab=bnb&step=40&theme=dark&help=bnb (links and screenshots).
// data = survey | subset | example selects the students and starts a run; algo = pipeline | hill | astar.
const HASH = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
function startStep(def) { const v = HASH.step; HASH.step = null; return v == null || v === '' ? def : Number(v); }
(async function init() {
  try { state.cfg = await (await getRetry('/api/config')).json(); } catch (e) { notice('err', e.message); return; }
  buildForm(state.cfg);
  if (!state.cfg.csv) notice('info', 'No survey CSV on the server: use the small example or upload a CSV.');
  if (HASH.theme) setTheme(HASH.theme);
  if (HASH.data && DATASETS.some(d => d.key === HASH.data)) {
    F.students.value = HASH.data; F.students.onchange();
    if (HASH.algo) { F.method.value = HASH.algo; updateAlgorithm(); }
    run();
  }
})();
