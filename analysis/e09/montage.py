"""The montage card of the walk viewers: the walk's image sequence, full screen if wished, each image held for a time set by a value the
walk tracked. Injected into every viewer page by analysis/e09/walk_viewer.py (and so into analysis/e12/walk_viewer.py's pages).

The hold of step i is base(i) x factor(value(i)), rescaled to the chosen total length:
- base: uniform, or the log clock of the Task 7 films (analysis/h0111/task7_appetite.py): step k shown for log((k+1+c)/(k+c)), with c
  set so that the first 50 steps take a chosen share of the time, so that the sequence accelerates;
- factor: from the value's rank within the chosen steps (L^(2p-1)), or, as in Task 7 cut B, its ratio to the median, limited to 1/L..L;
  high values hold longer or shorter; optionally a trailing mean first (no look-ahead);
- values: whatever the page carries (novelty, progress, interest, drive, distance, quirks, ...), plus "appetite": minus the slope of log
  held-out error over a trailing window, per 1,000 steps, floored at 0 (Task 7's definition; the learning rate itself is fixed).
Nothing here touches a walker: it is a re-timing of what the walk logged. Settings persist in the browser (localStorage); the timing
can be saved as a CSV (step, tile, value, hold, start) to render a film from.
"""

MONTAGE = r"""
<style>
  #mfs { background:var(--panel); }
  #mbar { display:flex; gap:6px 10px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
  #mbar label { color:var(--muted); display:inline-flex; gap:4px; align-items:center; }
  #mbar input[type=number] { width:62px; font:inherit; padding:2px 4px; border:1px solid var(--line); border-radius:5px; }
  #mbar select { max-width:330px; }
  #mrow { display:grid; grid-template-columns: 378px minmax(300px,1fr); gap:12px; align-items:start; }
  #mview { position:relative; width:378px; height:378px; background:#111; border-radius:4px; overflow:hidden; }
  #mcv { width:100%; height:100%; display:block; }
  #mcap { position:absolute; left:8px; bottom:6px; right:8px; color:#fff; font:12px/1.35 system-ui; text-shadow:0 1px 3px #000, 0 0 2px #000; pointer-events:none; font-variant-numeric:tabular-nums; }
  #mtrace { display:none; }
  #mscrub { display:flex; align-items:center; gap:8px; width:378px; margin-top:6px; font-variant-numeric:tabular-nums; }
  #mscrub input[type=range] { flex:1; min-width:0; accent-color:#eb6834; }
  #mscrub button { padding:1px 8px; }
  #mtime { color:var(--muted); font-size:12px; white-space:nowrap; }
  #mfs.fs { background:#000; }
  #mfs.fs #mside { display:none; }
  #mfs.fs #mview { position:fixed; inset:0; width:100vw; height:100vh; border-radius:0; background:#000; }
  #mfs.fs #mbar { position:fixed; top:0; left:0; right:0; z-index:3; background:rgba(18,18,18,.82); color:#eee; padding:8px 14px; margin:0; transition:opacity .35s; }
  #mfs.fs #mbar label { color:#bbb; }
  #mfs.fs.idle #mbar, #mfs.fs.idle #mscrub { opacity:0; pointer-events:none; }
  #mfs.fs #mscrub { position:fixed; left:0; right:0; bottom:40px; width:auto; margin:0; z-index:3; padding:6px 14px; background:rgba(18,18,18,.72); transition:opacity .35s; }
  #mfs.fs #mtime { color:#ddd; font-size:13px; }
  #mfs.fs.notrace #mscrub { bottom:0; }
  #mfs.fs #mcap { left:18px; bottom:92px; font-size:15px; }
  #mfs.fs #mtrace { display:block; position:fixed; left:0; right:0; bottom:0; height:40px; width:100vw; z-index:2; opacity:.85; }
  #mfs.fs.notrace #mtrace { display:none; }
  #mfs.fs.notrace #mcap { bottom:54px; }
  #mfs.nocap #mcap { display:none; }
  #mfs.fs, #mfs.fs * { cursor:default; }
  #mfs.fs.hidecursor, #mfs.fs.hidecursor * { cursor:none; }
</style>
<script>
window.addEventListener('load', function () {
const film = document.getElementById('film').closest('.card');
film.insertAdjacentHTML('afterend', `
<div class="card" id="mcard">
  <h2><span>Montage: the sequence, timed by a value</span><span class="muted" style="text-transform:none;letter-spacing:0">a re-timing of what the walk logged; nothing here touches the walker</span></h2>
  <div id="mfs">
    <div id="mbar">
      <button id="mplay">▶ play</button>
      <button id="mfull" title="full screen (Esc leaves)">⛶ full screen</button>
      <label>value <select id="mser"></select></label>
      <label>high value → <select id="mdir"><option value="1">longer hold</option><option value="-1">shorter hold</option></select></label>
      <label>scale <select id="mmode"><option value="rank">rank in walk</option><option value="ratio">ratio to median (Task 7)</option></select></label>
      <label title="factor limited to 1/L..L">strength L <input type="number" id="mL" min="1" max="64" step="0.5"></label>
      <label title="trailing mean over this many steps before mapping (0 = none)">smooth <input type="number" id="msm" min="0" max="2000" step="1"></label>
      <label title="trailing window of the appetite fit, steps">appetite window <input type="number" id="mapw" min="50" max="5000" step="25"></label>
      <label>clock <select id="mclock"><option value="log">log clock (accelerating)</option><option value="uniform">uniform</option></select></label>
      <label title="share of the total time taken by the first 50 steps (log clock)">first 50 steps <input type="number" id="mf50" min="1" max="90" step="1">%</label>
      <label>length <input type="number" id="mtot" min="5" max="36000" step="5">s</label>
      <label>steps <input type="number" id="mfrom" min="0" step="1">–<input type="number" id="mto" min="0" step="1"></label>
      <button id="mcur" title="start the montage at the viewer's cursor">from cursor</button>
      <label>image <select id="mpix"><option value="sharp">sharp (integer ×)</option><option value="fill">fill (smooth)</option></select></label>
      <label><input type="checkbox" id="mcapon"> caption</label>
      <label><input type="checkbox" id="mtron"> trace</label>
      <label><input type="checkbox" id="mloop"> loop</label>
      <button id="mcsv" title="the timing as CSV: step, tile, value, hold, start">timing CSV</button>
    </div>
    <div id="mrow">
      <div id="mleft">
        <div id="mview"><canvas id="mcv"></canvas><div id="mcap"></div></div>
        <div id="mscrub"><button id="mplay2" title="play / pause (Space in full screen)">▶</button><input type="range" id="mseek" min="0" max="10000" step="1" value="0" title="drag to move through the montage; scroll on the image to step"><span id="mtime"></span></div>
      </div>
      <div id="mside">
        <canvas id="mprev"></canvas>
        <div id="mstats" class="help" style="margin-top:6px"></div>
        <div class="help" style="margin-top:6px">Each image is held for base × factor, rescaled to the length. The log clock is the Task 7 films' (the first steps slow, then faster and faster); the factor comes from the chosen value. Pausing moves the viewer above to that step. Drag the bar under the image to move through it like a video; scroll on the image to step. Keys in full screen: Space pause · ←/→ step (Shift ×10) · J/L −/+ 10 s · Home/End · [ / ] value · ↑/↓ strength · C caption · T trace · Esc leave.</div>
      </div>
    </div>
    <canvas id="mtrace"></canvas>
  </div>
</div>`);

const $ = id => document.getElementById(id);
const E = window.EYE || null;
const T = E && E.tile ? E.tile : S.tile;
const fin = v => v !== null && v !== undefined && isFinite(v);

// ---- the values the page carries
function lastLE(steps, vals) { // per walk step: the last logged value at or before it (no look-ahead)
  const out = new Array(N).fill(null); let j = -1;
  for (let i = 0; i < N; i++) { while (j + 1 < steps.length && steps[j + 1] <= i) j++; out[i] = j >= 0 ? vals[j] : null; }
  return out;
}
function appetite(win) {
  const x = D.held.step, y = D.held.mse.map(v => v > 0 ? Math.log(v) : null), a = [];
  for (let k = 0; k < x.length; k++) {
    let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let j = 0; j <= k; j++) if (x[j] > x[k] - win && fin(y[j])) { n++; sx += x[j]; sy += y[j]; sxx += x[j] * x[j]; sxy += x[j] * y[j]; }
    const den = n * sxx - sx * sx;
    a.push(n >= 4 && den > 0 ? Math.max(0, -1000 * (n * sxy - sx * sy) / den) : null);
  }
  return lastLE(x, a);
}
const SER = [];
const add = (key, label, get) => SER.push({ key, label, get });
const arr = (key, label, a) => { if (a && a.length === N && a.some(fin)) add(key, label, () => a); };
add('none', 'none: the clock alone', () => null);
add('appetite', 'appetite: how fast held-out error falls (learning, Task 7)', () => appetite(+$('mapw').value || 200));
arr('heldout', 'held-out error (what it has learned of the world)', lastLE(D.held.step, D.held.mse));
arr('err', 'error after training on this tile', S.err);
arr('g', 'learning progress g (chosen tile)', S.g);
arr('gz', 'learning progress, z at the choice', S.gz);
arr('n', 'novelty n (chosen tile)', S.n);
arr('nz', 'novelty, z at the choice', S.nz);
arr('I', 'interest I (chosen tile)', S.I);
arr('maxI', 'interest of the best offer', S.maxI);
arr('d', 'drive d (short − long)', S.d);
arr('ds', 'drive, short average', S.ds);
arr('dl', 'drive, long average', S.dl);
arr('r', 'radius / distance offered (km)', S.r);
arr('dist', 'distance moved (km)', S.dist);
arr('cloud', 'cloud cover of the scene (%)', S.cloud);
arr('visit', 'visit number of the cell', S.visit);
arr('gap', 'steps since the last visit to the cell', S.gap);
if (E && E.ngl) {
  arr('ngl', 'glance novelty', E.ngl); arr('ngr', 'grid novelty (top-k crops)', E.ngr); arr('nv1', 'v1 shadow novelty', E.nv1);
  arr('prog', 'learning progress (two eyes)', E.prog);
  arr('egl', 'surprise: glance', E.egl); arr('egr', 'surprise: grid mean', E.egr); arr('egm', 'surprise: grid max', E.egm);
  arr('p', 'choice probability of the offer taken', E.p);
  ['glance', 'grid', 'progress'].forEach((nm, k) => { arr('z' + k, nm + ', z at the choice', E.z[k]); arr('sh' + k, nm + ', share of interest', E.sh[k]); arr('lift' + k, nm + ', lift at the choice', E.lift[k]); });
  if (E.tq) for (const [k, lab] of [['cloud', 'QA cloud share'], ['fill', 'fill share'], ['stripe', 'stripe share'], ['at255', 'DN 255 share'], ['satflag', 'saturation-flag share']]) arr('q_' + k, 'quirk: ' + lab + ' (never shown to the walker)', E.tq[k]);
  if (E.meta && E.meta.sun_elevation) arr('sun', 'sun elevation (°)', E.meta.sun_elevation);
  if (E.meta && E.meta.wait) arr('wait', 'days waited (time offer)', E.meta.wait);
  if (E.meta && E.meta.offset) arr('offset', 'tile date − clock (days)', E.meta.offset);
}
add('step', 'step number (a ramp)', () => Array.from({ length: N }, (_, i) => i));
$('mser').innerHTML = SER.map((s, i) => `<option value="${i}">${s.label}</option>`).join('');

// ---- settings (kept in the browser between pages)
const KEY = 'eo_hike_montage';
const DEF = { ser: 'appetite', dir: '1', mode: 'ratio', L: 4, sm: 0, apw: 200, clock: 'log', f50: 10, tot: 600, pix: 'sharp', cap: true, tr: true, loop: false };
let P = Object.assign({}, DEF); try { Object.assign(P, JSON.parse(localStorage.getItem(KEY) || '{}')); } catch (e) {}
const si = SER.findIndex(s => s.key === P.ser);
$('mser').value = si >= 0 ? si : 1; $('mdir').value = P.dir; $('mmode').value = P.mode; $('mL').value = P.L; $('msm').value = P.sm; $('mapw').value = P.apw;
$('mclock').value = P.clock; $('mf50').value = P.f50; $('mtot').value = P.tot; $('mpix').value = P.pix; $('mcapon').checked = P.cap; $('mtron').checked = P.tr; $('mloop').checked = P.loop;
$('mfrom').value = 0; $('mto').value = N - 1; $('mfrom').max = $('mto').max = N - 1;
function save() {
  P = { ser: SER[+$('mser').value].key, dir: $('mdir').value, mode: $('mmode').value, L: +$('mL').value, sm: +$('msm').value, apw: +$('mapw').value,
        clock: $('mclock').value, f50: +$('mf50').value, tot: +$('mtot').value, pix: $('mpix').value, cap: $('mcapon').checked, tr: $('mtron').checked, loop: $('mloop').checked };
  try { localStorage.setItem(KEY, JSON.stringify(P)); } catch (e) {}
}

// ---- the timing
let A = 0, B = N - 1, n = N, H = [], ST = [], VAL = [], FAC = [], note = '';
function logC(n, share) { // c with log((50+c)/c) / log((n+c)/c) = share
  const f = c => Math.log((50 + c) / c) / Math.log((n + c) / c) - share;
  let lo = Math.log(1e-4), hi = Math.log(1e9);
  if (f(Math.exp(hi)) > 0) return Math.exp(hi);
  for (let k = 0; k < 80; k++) { const m = (lo + hi) / 2; if (f(Math.exp(m)) > 0) lo = m; else hi = m; }
  return Math.exp((lo + hi) / 2);
}
function compute() {
  save();
  A = Math.max(0, Math.min(N - 1, +$('mfrom').value || 0)); B = Math.max(A, Math.min(N - 1, +$('mto').value || N - 1)); n = B - A + 1;
  const L = Math.max(1, +$('mL').value || 1), sm = Math.max(0, Math.round(+$('msm').value || 0)), dir = +$('mdir').value;
  // base
  let base = new Array(n).fill(1); note = '';
  if ($('mclock').value === 'log' && n > 50) {
    const share = Math.min(0.9, Math.max(50 / n + 1e-6, (+$('mf50').value || 10) / 100)), c = logC(n, share);
    base = Array.from({ length: n }, (_, k) => Math.log((k + 1 + c) / (k + c)));
  }
  // value, trailing mean
  const raw = SER[+$('mser').value].get();
  VAL = raw ? raw.slice(A, B + 1) : new Array(n).fill(null);
  let v = VAL;
  if (raw && sm > 1) { v = []; let s = 0, c = 0; const q = [];
    for (let k = 0; k < n; k++) { const x = VAL[k]; q.push(x); if (fin(x)) { s += x; c++; } if (q.length > sm) { const o = q.shift(); if (fin(o)) { s -= o; c--; } } v.push(c ? s / c : null); } }
  // factor
  FAC = new Array(n).fill(1);
  const fv = []; v.forEach((x, k) => { if (fin(x)) fv.push([x, k]); });
  if (raw && fv.length > 1) {
    let mode = $('mmode').value;
    if (mode === 'ratio') { const s0 = fv.map(([x]) => x).sort((a, b) => a - b); if (s0[0] < 0 || !(s0[Math.floor(s0.length / 2)] > 0)) { mode = 'rank'; note = 'ratio to median needs values ≥ 0 and a median above 0: rank used. '; } }
    if (mode === 'rank') { fv.sort((a, b) => a[0] - b[0]); fv.forEach(([x, k], r) => { FAC[k] = Math.pow(L, 2 * (r / (fv.length - 1)) - 1); }); }
    else { const s = fv.map(([x]) => x).sort((a, b) => a - b), med = s[Math.floor(s.length / 2)];
      fv.forEach(([x, k]) => { FAC[k] = Math.min(L, Math.max(1 / L, x / med)); }); }
    if (dir < 0) FAC = FAC.map(f => 1 / f);
    if (fv.length < n) note += `${(n - fv.length).toLocaleString('en')} steps without a value hold at factor 1. `;
  }
  const tot = Math.max(1, +$('mtot').value || 600);
  H = base.map((b, k) => b * FAC[k]); const sum = H.reduce((a, b) => a + b, 0); H = H.map(h => h * tot / sum);
  ST = [0]; for (let k = 0; k < n; k++) ST.push(ST[k] + H[k]);
  // stats
  const frame = 1 / 60, under = H.filter(h => h < frame).length, half = ST.findIndex(t => t >= tot / 2);
  const ms = h => h >= 1 ? h.toFixed(2) + ' s' : (h * 1000 < 10 ? (h * 1000).toFixed(1) : Math.round(h * 1000)) + ' ms';
  const sorted = H.slice().sort((a, b) => a - b);
  $('mstats').innerHTML = `${n.toLocaleString('en')} steps in ${Math.floor(tot / 60)}:${String(Math.round(tot % 60)).padStart(2, '0')} · first hold ${ms(H[0])}, last ${ms(H[n - 1])} · median ${ms(sorted[Math.floor(n / 2)])}, shortest ${ms(sorted[0])}, longest ${ms(sorted[n - 1])}` +
    ` · <b>${(100 * under / n).toFixed(0)} %</b> of steps shorter than one frame at 60 Hz (stroboscopic: skipped) · half the time is spent on the first ${(100 * half / n).toFixed(0)} % of steps. ${note}`;
  drawPrev(); drawTrace();
}

// ---- preview: hold per step (log scale) and the value behind it
function prepC(cv, w, h) { const r = devicePixelRatio || 1; cv.width = Math.round(w * r); cv.height = Math.round(h * r); cv.style.width = w + 'px'; cv.style.height = h + 'px'; const g = cv.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0); return g; }
function profile(g, w, h, L, R, Tp, Bt, dark) {
  const lh = H.map(x => Math.log10(Math.max(x, 1e-5))), lo = Math.min(...lh), hi = Math.max(...lh, lo + 1e-6);
  const X = k => L + k / Math.max(1, n - 1) * (w - L - R), Y = v => Tp + (1 - (v - lo) / (hi - lo)) * (h - Tp - Bt);
  // value (rank-normalised), faint
  const fv = VAL.map((x, k) => [x, k]).filter(([x]) => fin(x));
  if (fv.length > 1) { const s = fv.map(([x]) => x).sort((a, b) => a - b), q = x => { let a = 0, b = s.length; while (a < b) { const m = (a + b) >> 1; if (s[m] < x) a = m + 1; else b = m; } return a / (s.length - 1); };
    g.fillStyle = dark ? 'rgba(235,104,52,.35)' : 'rgba(235,104,52,.28)'; const step = Math.max(1, Math.floor(n / (w - L - R)));
    for (const [x, k] of fv) if (k % step === 0) g.fillRect(X(k), Tp + (1 - q(x)) * (h - Tp - Bt) - 1, 1.5, 2); }
  // hold
  g.strokeStyle = dark ? '#eee' : COL.ink; g.lineWidth = 1.2; g.beginPath();
  const stp = Math.max(1, Math.floor(n / (2 * (w - L - R))));
  for (let k = 0; k < n; k += stp) { const x = X(k), y = Y(lh[k]); k ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke();
  // one frame at 60 Hz
  const yf = Y(Math.log10(1 / 60)); if (yf > Tp && yf < h - Bt) { g.strokeStyle = dark ? 'rgba(255,255,255,.35)' : COL.faint; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(L, yf); g.lineTo(w - R, yf); g.stroke(); g.setLineDash([]); }
  return { X, Y, lo, hi, yf };
}
function drawPrev() {
  const cv = $('mprev'), w = cv.parentElement.clientWidth || 600, h = 230, g = prepC(cv, w, h);
  g.clearRect(0, 0, w, h);
  const L = 54, R = 8, Tp = 8, Bt = 22, p = profile(g, w, h, L, R, Tp, Bt, false);
  g.font = '11px system-ui'; g.fillStyle = COL.faint; g.textAlign = 'right';
  for (let e = Math.ceil(p.lo); e <= Math.floor(p.hi); e++) { const y = p.Y(e), s = Math.pow(10, e); g.fillText(s >= 1 ? s + ' s' : s * 1000 + ' ms', L - 6, y + 4); g.strokeStyle = COL.grid; g.beginPath(); g.moveTo(L, y); g.lineTo(w - R, y); g.stroke(); }
  if (p.yf > Tp && p.yf < h - Bt) g.fillText('1 frame', L - 6, p.yf - 6);
  g.textAlign = 'center'; for (let q = 0; q <= 4; q++) { const k = Math.round(q * (n - 1) / 4); g.fillText((A + k).toLocaleString('en'), p.X(k), h - 6); }
  g.textAlign = 'left'; g.fillStyle = COL.muted; g.fillText('hold per step (log) · dots: the value, by rank · dashed: one frame at 60 Hz', L + 4, Tp + 10);
  const k = pos - 0; if (k >= 0 && k < n) { g.strokeStyle = '#eb6834'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(p.X(k), Tp); g.lineTo(p.X(k), h - Bt); g.stroke(); }
}
function drawTrace() {
  const cv = $('mtrace'); if (!$('mfs').classList.contains('fs')) return;
  const w = window.innerWidth, h = 40, g = prepC(cv, w, h);
  g.fillStyle = 'rgba(0,0,0,.6)'; g.fillRect(0, 0, w, h);
  const p = profile(g, w, h, 10, 10, 4, 4, true);
  // the playhead by time, not by step: where in the film we are
  const t = ST[Math.min(pos, n)] || 0, tot = ST[n] || 1;
  g.fillStyle = 'rgba(255,255,255,.12)'; g.fillRect(10, 0, (w - 20) * t / tot, h);
  g.strokeStyle = '#eb6834'; g.lineWidth = 2; g.beginPath(); g.moveTo(p.X(pos), 0); g.lineTo(p.X(pos), h); g.stroke();
}

// ---- the stage
const cv = $('mcv'), gx = cv.getContext('2d');
const cache = new Map();
function img(i) { const t = T[i]; let im = cache.get(t); if (!im) { im = new Image(); im.decoding = 'async'; im.src = 'tiles/' + t + '.jpg'; cache.set(t, im); if (cache.size > 600) cache.delete(cache.keys().next().value); } return im; }
let pos = 0, shown = -1;
function sizeStage() { const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1; cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d); shown = -1; }
function paint(k) {
  const i = A + k, im = img(i);
  if (!im.complete || !im.naturalWidth) { im.onload = () => { if (pos === k) { shown = -1; paint(k); } }; return; }
  const W = cv.width, Ht = cv.height, iw = im.naturalWidth, ih = im.naturalHeight, sharp = $('mpix').value === 'sharp';
  let s = Math.min(W / iw, Ht / ih); if (sharp && s >= 1) s = Math.floor(s);
  gx.fillStyle = '#000'; gx.fillRect(0, 0, W, Ht); gx.imageSmoothingEnabled = !sharp;
  gx.drawImage(im, Math.round((W - iw * s) / 2), Math.round((Ht - ih * s) / 2), Math.round(iw * s), Math.round(ih * s));
  shown = k; caption(k);
}
function caption(k) {
  if (!$('mcapon').checked) return;
  const i = A + k, s = SER[+$('mser').value], v = VAL[k];
  const date = E && E.meta ? (E.meta.clock ? 'clock ' + E.meta.clock[i] + ' · ' : '') + (E.meta.timestamp ? E.meta.timestamp[i] : '') : '';
  const h = H[k], hs = h >= 1 ? h.toFixed(2) + ' s' : Math.round(h * 1000) + ' ms';
  $('mcap').innerHTML = `step ${i.toLocaleString('en')} · ${date}${date ? ' · ' : ''}${S.lat[i].toFixed(2)}°, ${S.lon[i].toFixed(2)}°<br>` +
    (s.key === 'none' ? '' : `${s.label.split(':')[0]}: ${fin(v) ? (+v).toPrecision(3) : '—'} · `) + `hold ${hs}`;
}

// ---- playback
let mplay = false, t0 = 0, tm0 = 0, curT = 0, seeking = false;
const clk = s => { s = Math.max(0, s); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = Math.floor(s % 60); return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(x).padStart(2, '0'); };
function showTime() {
  const tot = ST[n] || 1;
  if (!seeking) $('mseek').value = Math.round(10000 * curT / tot);
  $('mtime').textContent = `${clk(curT)} / ${clk(Math.round(tot))} · step ${(A + pos).toLocaleString('en')}`;
}
function stepAt(t) { let a = 0, b = n - 1; while (a < b) { const m = (a + b + 1) >> 1; if (ST[m] <= t) a = m; else b = m - 1; } return a; }
function preload(k) { const t = ST[k], lim = t + 4; for (let j = k + 1, c = 0; j < n && ST[j] < lim && c < 160; j++, c++) img(A + j); }
function frame(now) {
  if (!mplay) return;
  const tm = tm0 + (now - t0) / 1000;
  let k = pos; while (k < n - 1 && ST[k + 1] <= tm) k++;
  if (tm >= ST[n]) { if ($('mloop').checked) { pos = 0; curT = 0; t0 = now; tm0 = 0; requestAnimationFrame(frame); return; } pos = n - 1; curT = ST[n]; stop(); return; }
  curT = tm;
  if (k !== pos || shown !== pos) { pos = k; paint(pos); preload(pos); }
  drawTrace(); showTime();
  requestAnimationFrame(frame);
}
function playLabels() { $('mplay').textContent = mplay ? '❚❚ pause' : '▶ play'; $('mplay2').textContent = mplay ? '❚❚' : '▶'; }
function start() {
  if (pos >= n - 1 && curT >= ST[n] - 1e-9) { pos = 0; curT = 0; }
  if (!(curT >= ST[pos] && curT < ST[pos + 1])) curT = ST[pos];
  mplay = true; t0 = performance.now(); tm0 = curT; playLabels(); preload(pos); requestAnimationFrame(frame);
}
function stop(sync = true) { mplay = false; playLabels(); drawPrev(); drawTrace(); paint(pos); showTime(); if (sync && typeof go === 'function') go(A + pos); }
$('mplay').onclick = $('mplay2').onclick = () => mplay ? stop() : start();
function seekT(t, quiet) { // move the montage to time t (s); keeps playing if it was
  t = Math.max(0, Math.min(ST[n] - 1e-6, t)); curT = t; pos = stepAt(t);
  if (mplay) { t0 = performance.now(); tm0 = t; }
  paint(pos); preload(pos); drawTrace(); showTime(); if (!quiet) drawPrev();
}
function restartAt(k) { k = Math.max(0, Math.min(n - 1, k)); seekT(ST[k]); }
// the seek bar: dragging pauses, releasing resumes if it was playing
let wasPlaying = false;
const seek = $('mseek');
seek.addEventListener('pointerdown', () => { seeking = true; wasPlaying = mplay; if (mplay) { mplay = false; playLabels(); } });
seek.addEventListener('input', () => { seekT(seek.value / 10000 * ST[n], true); });
seek.addEventListener('change', () => { seeking = false; seekT(seek.value / 10000 * ST[n]); if (wasPlaying) start(); else if (typeof go === 'function') go(A + pos); wasPlaying = false; seek.blur(); });
// scroll on the image: one step per notch (Shift: 10), paused
let wheelAcc = 0;
$('mview').addEventListener('wheel', e => {
  e.preventDefault(); wheelAcc += Math.abs(e.deltaY) > Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
  const unit = e.deltaMode === 1 ? 1 : 40, k = Math.trunc(wheelAcc / unit); if (!k) return; wheelAcc -= k * unit;
  if (mplay) stop(false); restartAt(pos + k * (e.shiftKey ? 10 : 1));
}, { passive: false });
// the trace in full screen: click or drag to seek
let traceDrag = false;
const traceSeek = e => { const r = $('mtrace').getBoundingClientRect(); restartAt(Math.round((e.clientX - r.left - 10) / (r.width - 20) * (n - 1))); };
$('mtrace').addEventListener('pointerdown', e => { traceDrag = true; $('mtrace').setPointerCapture(e.pointerId); traceSeek(e); });
$('mtrace').addEventListener('pointermove', e => { if (traceDrag) traceSeek(e); });
$('mtrace').addEventListener('pointerup', () => { traceDrag = false; });

// ---- full screen
const fs = $('mfs');
function fsEl() { return document.fullscreenElement || document.webkitFullscreenElement; }
$('mfull').onclick = () => { if (fsEl()) (document.exitFullscreen || document.webkitExitFullscreen).call(document); else (fs.requestFullscreen || fs.webkitRequestFullscreen).call(fs); };
function onFs() { const on = fsEl() === fs; fs.classList.toggle('fs', on); $('mfull').textContent = on ? '✕ leave full screen' : '⛶ full screen'; setTimeout(() => { sizeStage(); paint(pos); drawTrace(); }, 60); if (!on) fs.classList.remove('idle'); }
document.addEventListener('fullscreenchange', onFs); document.addEventListener('webkitfullscreenchange', onFs);
let idleT = null;
fs.addEventListener('mousemove', () => { fs.classList.remove('idle', 'hidecursor'); clearTimeout(idleT);
  idleT = setTimeout(() => { if (fs.classList.contains('fs') && mplay && !$('mbar').matches(':hover') && !$('mscrub').matches(':hover')) fs.classList.add('idle', 'hidecursor'); }, 2200); });
const setCls = () => { fs.classList.toggle('nocap', !$('mcapon').checked); fs.classList.toggle('notrace', !$('mtron').checked); };

// ---- keys (only while full screen; otherwise the viewer's own keys apply)
window.addEventListener('keydown', e => {
  if (!fs.classList.contains('fs')) return;
  if (e.target.tagName === 'SELECT' || (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox')) return;
  const k = e.key, m = e.shiftKey ? 10 : 1;
  if (k === ' ') { mplay ? stop() : start(); }
  else if (k === 'j' || k === 'J') seekT(curT - 10); else if (k === 'l' || k === 'L') seekT(curT + 10);
  else if (k === 'Home') restartAt(0); else if (k === 'End') restartAt(n - 1);
  else if (k === 'ArrowRight') restartAt(pos + m); else if (k === 'ArrowLeft') restartAt(pos - m);
  else if (k === ']' || k === '[') { const s = $('mser'); s.value = (+s.value + (k === ']' ? 1 : SER.length - 1)) % SER.length; recompute(); }
  else if (k === 'ArrowUp' || k === 'ArrowDown') { $('mL').value = Math.max(1, Math.min(64, (+$('mL').value || 1) * (k === 'ArrowUp' ? 1.5 : 1 / 1.5))).toFixed(1); recompute(); }
  else if (k === 'c' || k === 'C') { $('mcapon').checked = !$('mcapon').checked; setCls(); save(); paint(pos); }
  else if (k === 't' || k === 'T') { $('mtron').checked = !$('mtron').checked; setCls(); save(); drawTrace(); }
  else return;
  e.preventDefault(); e.stopImmediatePropagation();
}, true);

// ---- wiring
function recompute() { const was = mplay, i = A + pos; if (was) mplay = false; compute(); pos = Math.max(0, Math.min(n - 1, i - A)); curT = ST[pos]; paint(pos); drawPrev(); showTime(); if (was) start(); }
['mser', 'mdir', 'mmode', 'mL', 'msm', 'mapw', 'mclock', 'mf50', 'mtot', 'mfrom', 'mto'].forEach(id => $(id).addEventListener('change', recompute));
['mpix'].forEach(id => $(id).addEventListener('change', () => { save(); shown = -1; paint(pos); }));
['mcapon', 'mtron', 'mloop'].forEach(id => $(id).addEventListener('change', () => { save(); setCls(); paint(pos); drawTrace(); }));
$('mcur').onclick = () => { $('mfrom').value = cur; recompute(); restartAt(0); };
$('mprev').addEventListener('click', e => { const r = $('mprev').getBoundingClientRect(), x = e.clientX - r.left; restartAt(Math.round((x - 54) / (r.width - 62) * (n - 1))); });
$('mcsv').onclick = () => {
  const s = SER[+$('mser').value], rows = ['step,tile,value,hold_s,start_s'];
  for (let k = 0; k < n; k++) rows.push(`${A + k},${T[A + k]},${fin(VAL[k]) ? VAL[k] : ''},${H[k].toFixed(6)},${ST[k].toFixed(6)}`);
  const head = `# ${D.run} · value: ${s.label} · ${JSON.stringify(P)}\n`;
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([head + rows.join('\n') + '\n'], { type: 'text/csv' }));
  a.download = `${D.run.replace(/[\/]/g, '_')}_montage_${s.key}.csv`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};
window.addEventListener('resize', () => { sizeStage(); paint(pos); drawPrev(); drawTrace(); });
setCls(); compute(); sizeStage(); paint(0); showTime();
});
</script>
"""


def inject(html: str) -> str:
    """Add the montage card and its script before the page's last </body>."""
    i = html.rindex("</body>")
    return html[:i] + MONTAGE + html[i:]
