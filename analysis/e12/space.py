"""The latent-space card of the walk viewer (analysis/e12/walk_viewer.py), for walks logged with `log_space: N` (agent/eyes.py).

What it shows: the glance eye's memory, one point per remembered tile, in 3D.
- The space: every remembered glance as the current glance network encodes it (unit-normalised, as novelty measures distance).
  The network changes at every step, so the space moves. Snapshots every N steps (all memories re-encoded with the network of that
  moment) are aligned to the final snapshot by a rotation only (orthogonal Procrustes: nothing is stretched), then projected onto the
  final snapshot's first three principal components. Between snapshots, positions are interpolated; a tile appears where the network
  that had just trained on it put it.
- Two layouts. "Neighbourhoods" (default): t-SNE in 3D on each snapshot (distances within one snapshot only, so no alignment of
  networks is needed), each started from the previous snapshot's layout and turned to match it, so the picture changes as the space
  does; it keeps who is near whom (what novelty uses: the distance to the k nearest memories) and distorts distances between far groups.
  "Linear" (PCA, as described above): keeps large-scale directions, loses most neighbourhoods once the space has grown.
- Faithfulness, stated on the card: the share of variance the three components keep, and how many of each memory's 10 nearest
  neighbours in 64-d are also among its 10 nearest in the 3D view (chance: 10 / (n - 1)). No 3D view preserves 64-d distances.
- What one step does to the space (the "update footprint"): a training step changes the network's weights, which live in no place of
  the latent space; but it moves every remembered tile's encoding and changes how well each one is reconstructed. The card colours
  each memory by how far this one step moved it, or by how its reconstruction error changed (learned: fell; interference: rose).

    .venv/bin/python analysis/e12/walk_viewer.py runs/landsat1/<run>     # the card appears when <run>/space.npz exists
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

K_NN = 10


def _procrustes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R (orthogonal) minimising |a R - b|."""
    u, _, vt = np.linalg.svd(a.T @ b)
    return u @ vt


def _knn_overlap(hi: np.ndarray, lo: np.ndarray, k: int = K_NN) -> float:
    n = len(hi)
    if n <= k + 1:
        return float("nan")
    def nn(x):
        q = (x ** 2).sum(1)
        d = q[:, None] + q[None, :] - 2 * x @ x.T
        np.fill_diagonal(d, np.inf)
        return np.argsort(d, axis=1)[:, :k]
    a, b = nn(hi), nn(lo)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(n)]))


def _tsne_layouts(snaps: list[np.ndarray], snap_n: np.ndarray, n_pts: int) -> tuple[list[np.ndarray], np.ndarray, float]:
    """t-SNE (3D) per snapshot, each started from the previous layout (new points at their nearest old neighbour) and turned onto it;
    each layout scaled to unit max radius. Births: a new point appears at its nearest old neighbour's place in the previous layout."""
    from sklearn.manifold import TSNE

    P, B, prev = [], np.zeros((n_pts, 3)), None
    for k, S in enumerate(snaps):
        n = len(S)
        if n < 6:
            Y = np.zeros((n, 3))
        else:
            if prev is None:
                init = "pca"
            else:
                m = len(prev)
                q = (S ** 2).sum(1)
                d = q[m:, None] + q[None, :m] - 2 * S[m:] @ S[:m].T
                nn = d.argmin(1) if n > m else np.zeros(0, int)
                init = np.vstack([prev, prev[nn] + 1e-3 * np.random.default_rng(k).standard_normal((n - m, 3))])
                init = init / (init[:, 0].std() or 1.0) * 1e-4 * 1e4  # sklearn's own PCA init has std 1e-4 x its scale; keep it moderate
                for j, i in enumerate(range(m, n)):
                    B[i] = prev[nn[j]]
            Y = TSNE(3, perplexity=min(30.0, (n - 1) / 3.0), init=init, random_state=0, learning_rate="auto").fit_transform(S)
            if prev is not None:  # turn (and mirror if need be) onto the previous layout
                m = len(prev)
                Yc, Pc = Y[:m] - Y[:m].mean(0), prev - prev.mean(0)
                R = _procrustes(Yc, Pc)
                Y = (Y - Y[:m].mean(0)) @ R + prev.mean(0)
        Y = Y / (np.abs(Y).max() or 1.0)
        if prev is None:
            B[:n] = Y
        P.append(Y)
        prev = Y
    knn = _knn_overlap(snaps[-1][:2000], P[-1][:2000]) if P else float("nan")
    if len(P) and len(snaps[-1]) < n_pts:  # points after the last snapshot: born at their nearest neighbour (last layout)
        pass
    return P, B, knn


def space_data(rd: Path) -> dict | None:
    p = rd / "space.npz"
    if not p.exists():
        return None
    s = np.load(p)
    z, steps = s["z"].astype(np.float64), s["step"].astype(int)
    snap_n, snap_step = s["snap_n"].astype(int), s["snap_step"].astype(int)
    snaps = np.split(s["snap"].astype(np.float64), np.cumsum(snap_n)[:-1]) if len(snap_n) else []
    F = snaps[-1] if snaps else z  # the final space (the last snapshot)
    mu = F.mean(0)
    _, sv, vt = np.linalg.svd(F - mu, full_matrices=False)
    V = vt[:3].T
    var3 = float((sv[:3] ** 2).sum() / (sv ** 2).sum())
    Rs = [_procrustes(S, F[: len(S)]) for S in snaps]
    proj = lambda x, R: (x @ R - mu) @ V  # noqa: E731
    P = [proj(S, R) for S, R in zip(snaps, Rs)]
    # birth: where the network that had just trained on a tile put it, rotated with the next snapshot's rotation
    kk = np.searchsorted(snap_step, np.arange(len(z)))
    B = np.stack([proj(z[i : i + 1], Rs[min(kk[i], len(Rs) - 1)])[0] if Rs else (z[i] - mu) @ V for i in range(len(z))])
    scale = float(np.abs(np.concatenate([B] + P)).max()) or 1.0
    P3 = proj(F, np.eye(F.shape[1]))
    knn = _knn_overlap(F[:2000], P3[:2000])
    # per step: how far each earlier memory moved (log-quantised to uint8) and how its error changed (int8, scaled by the 99th pct)
    disp, derr, nb = s["disp"].astype(np.float64), s["derr"].astype(np.float64), s["n_before"].astype(int)
    dpos = disp[disp > 0]
    d_lo, d_hi = (float(np.percentile(dpos, 1)), float(dpos.max())) if len(dpos) else (1e-6, 1.0)
    dq = np.clip(np.round(255 * np.log(np.maximum(disp, d_lo) / d_lo) / np.log(d_hi / d_lo)), 0, 255).astype(np.uint8)
    e99 = float(np.percentile(np.abs(derr), 99)) if len(derr) else 1.0
    eq = np.clip(np.round(127 * derr / max(e99, 1e-12)), -127, 127).astype(np.int8)
    mean_disp = [float(disp[a:b].mean()) if b > a else None for a, b in zip(np.r_[0, np.cumsum(nb)[:-1]], np.cumsum(nb))]
    r = lambda a: np.round(np.asarray(a) / scale, 4).ravel().tolist()  # noqa: E731
    Pt, Bt, knn_t = _tsne_layouts(snaps, snap_n, len(z))
    rt = lambda a: np.round(np.asarray(a), 4).ravel().tolist()  # noqa: E731
    return {
        "tsne": {"P": [rt(x) for x in Pt], "B": rt(Bt), "knn": knn_t},
        "every": int(s["every"]), "n": int(len(z)), "step": steps.tolist(), "snap_step": snap_step.tolist(), "snap_n": snap_n.tolist(),
        "P": [r(x) for x in P], "B": r(B), "var3": var3, "knn": knn, "chance": K_NN / max(1, len(F) - 1),
        "nb": nb.tolist(), "dq": base64.b64encode(dq.tobytes()).decode(), "d_lo": d_lo, "d_hi": d_hi,
        "eq": base64.b64encode(eq.tobytes()).decode(), "e99": e99, "mean_disp": mean_disp, "err": np.round(s["err"], 6).tolist(),
    }


CARD = r"""
<style>
  #spfs { position:relative; }
  #spcv { width:100%; height:520px; display:block; background:#0e0e10; border-radius:6px; cursor:grab; touch-action:none; }
  #spcv:active { cursor:grabbing; }
  #spctl { display:flex; gap:6px 12px; align-items:center; flex-wrap:wrap; margin-bottom:6px; }
  #spctl label { color:var(--muted); display:inline-flex; gap:4px; align-items:center; }
  #spimg { position:absolute; pointer-events:none; display:none; box-shadow:0 0 0 2px #fff, 0 6px 30px rgba(0,0,0,.6); image-rendering:pixelated; }
  #spleg { position:absolute; left:10px; bottom:8px; color:#ddd; font:12px/1.35 system-ui; text-shadow:0 1px 2px #000; pointer-events:none; font-variant-numeric:tabular-nums; }
  #spfs.fs { background:#000; }
  #spfs.fs #spcv { position:fixed; inset:0; width:100vw; height:100vh; border-radius:0; }
  #spfs.fs #spctl { position:fixed; top:0; left:0; right:0; z-index:3; background:rgba(18,18,18,.82); color:#eee; padding:8px 14px; margin:0; transition:opacity .35s; }
  #spfs.fs #spctl label { color:#bbb; }
  #spfs.fs.idle #spctl { opacity:0; pointer-events:none; }
  #spfs.fs #spleg { position:fixed; left:18px; bottom:14px; font-size:15px; }
</style>
<div class="card" id="spcard">
  <h2><span>The walker's memory: the glance eye's space</span><span class="muted" style="text-transform:none;letter-spacing:0" id="spcap"></span></h2>
  <div id="spfs">
    <div id="spctl">
      <button id="spfull" title="full view: each new image appears, shrinks to its place in the space, and the space answers">⛶ full view</button>
      <button id="spplay">▶ play</button>
      <label>speed <select id="spspeed"><option value="0.5">0.5 steps/s</option><option value="1">1 step/s</option><option value="2" selected>2 steps/s</option><option value="4">4 steps/s</option><option value="8">8 steps/s</option><option value="20">20 steps/s</option></select></label>
      <label>layout <select id="splayout"><option value="tsne">neighbourhoods (t-SNE)</option><option value="pca">linear (PCA)</option></select></label>
      <label>colour <select id="spcol">
        <option value="step">when remembered (step)</option>
        <option value="disp">how far this step moved each memory</option>
        <option value="derr">what this step did to each memory's error</option>
        <option value="nov">glance novelty at the choice</option></select></label>
      <label><input type="checkbox" id="sprot" checked> turn slowly</label>
      <label><input type="checkbox" id="spthumb" checked> image of this step</label>
      <label><input type="checkbox" id="sppath" checked> last 12 steps</label>
      <span class="help">drag: turn · scroll: zoom · double-click: reset · hover: the tile</span>
    </div>
    <canvas id="spcv"></canvas>
    <img id="spimg" alt="">
    <div id="spleg"></div>
  </div>
  <canvas id="spdisp" style="margin-top:6px"></canvas>
  <div class="help" id="sphelp" style="margin-top:6px"></div>
</div>
"""

SCRIPT = r"""
<script>
(function(){
const SP = __SPACE__;
const anchor = document.getElementById('eyerow') || document.getElementById('mcard') || document.getElementById('film').closest('.card');
anchor.insertAdjacentHTML('afterend', `__CARD__`);
const $ = id => document.getElementById(id);
const E = window.EYE || null, TT = E && E.tile ? E.tile : S.tile;
const nPts = SP.n, nSnap = SP.snap_step.length;
const dq = Uint8Array.from(atob(SP.dq), c => c.charCodeAt(0)), eq = new Int8Array(Uint8Array.from(atob(SP.eq), c => c.charCodeAt(0)).buffer);
const off = [0]; SP.nb.forEach((v, i) => off.push(off[i] + v));
const stepRow = {}; SP.step.forEach((s, i) => stepRow[s] = i);
let B = SP.tsne.B, P = SP.tsne.P, LAY = 'tsne';
function setLayout(v) { LAY = v; B = v === 'tsne' ? SP.tsne.B : SP.B; P = v === 'tsne' ? SP.tsne.P : SP.P; posCache.clear(); }
$('sphelp').innerHTML = `One point per remembered tile (the glance eye: the whole tile at ~333 m/px), placed by the glance network's 64-number code of it, as novelty sees it (unit length). ` +
  `<b>The view is a projection of 64 dimensions into three, and loses much:</b> in the default layout (t-SNE, neighbourhoods) ${(100 * SP.tsne.knn).toFixed(0)} % of each memory's 10 nearest neighbours in 64-d are also among its 10 nearest here (chance ${(100 * SP.chance).toFixed(1)} %): near means near, but the distances between far groups mean little. ` +
  `The linear layout (PCA) keeps ${(100 * SP.var3).toFixed(0)} % of the variance and ${(100 * SP.knn).toFixed(0)} % of the neighbours. Novelty is the distance to the 10 nearest memories, so neighbourhoods are what matter. ` +
  `The network changes at every step, so the space moves: snapshots every ${SP.every} steps (all memories re-encoded with the network of that moment), each laid out from the one before, interpolated in between; a new tile appears next to its nearest memory. ` +
  `A step's training changes the network's weights, which have no place in this space; what it does have is a footprint: <i>how far this step moved each memory</i> and <i>what it did to each memory's reconstruction error</i> (blue: learned, error fell; red: interference, error rose). ` +
  `Below: how much each step moved the memories on average (the network's plasticity over the walk).`;

// ---- positions at step t (points 0..t): interpolate between the snapshots around t; a new point starts where it was born
const posCache = new Map();
function posAt(t) {
  if (posCache.has(t)) return posCache.get(t);
  const n = Math.min(nPts, t + 1), out = new Float32Array(3 * n);
  let k = SP.snap_step.findIndex(s => s >= t); if (k < 0) k = nSnap - 1;
  const s1 = SP.snap_step[k], s0 = k > 0 ? SP.snap_step[k - 1] : -1, P1 = P[k], P0 = k > 0 ? P[k - 1] : null, n0 = k > 0 ? SP.snap_n[k - 1] : 0;
  for (let i = 0; i < n; i++) {
    const born = i, a0 = (P0 && i < n0) ? s0 : born, w = s1 > a0 ? Math.min(1, Math.max(0, (t - a0) / (s1 - a0))) : 1;
    for (let d = 0; d < 3; d++) {
      const from = (P0 && i < n0) ? P0[3 * i + d] : B[3 * i + d], to = (P1 && 3 * i + d < P1.length) ? P1[3 * i + d] : B[3 * i + d];
      out[3 * i + d] = from + (to - from) * w;
    }
  }
  if (posCache.size > 64) posCache.delete(posCache.keys().next().value);
  posCache.set(t, out); return out;
}

// ---- colours
function viridis(t) { t = Math.max(0, Math.min(1, t)); const a = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]]; const x = t * 4, i = Math.min(3, Math.floor(x)), f = x - i; return a[i].map((v, k) => Math.round(v + (a[i + 1][k] - v) * f)); }
function heat(t) { t = Math.max(0, Math.min(1, t)); const a = [[40,40,48],[120,28,109],[229,92,48],[252,255,164]]; const x = t * 3, i = Math.min(2, Math.floor(x)), f = x - i; return a[i].map((v, k) => Math.round(v + (a[i + 1][k] - v) * f)); }
function diverge(v) { const t = Math.max(-1, Math.min(1, v)), g = [70, 70, 78]; const c = t < 0 ? [60, 130, 240] : [240, 80, 60]; const f = Math.abs(t); return g.map((x, k) => Math.round(x + (c[k] - x) * f)); }
const novRank = (() => { if (!E || !E.ngl) return null; const v = E.ngl.slice(0, nPts).map((x, i) => [x, i]).filter(a => a[0] !== null).sort((a, b) => a[0] - b[0]); const r = new Float32Array(nPts).fill(0.5); v.forEach(([x, i], k) => r[i] = k / Math.max(1, v.length - 1)); return r; })();
const sdCache = new Map();
function stepData(t) { // this step's slice of the footprint, with its own range (the colour is relative within the step)
  if (sdCache.has(t)) return sdCache.get(t);
  const row = stepRow[t]; if (row === undefined) return null;
  const a = off[row], n = SP.nb[row]; let lo = 255, hi = 0; for (let i = a; i < a + n; i++) { if (dq[i] < lo) lo = dq[i]; if (dq[i] > hi) hi = dq[i]; }
  const r = { a, n, lo, hi }; sdCache.set(t, r); return r;
}
function colourOf(i, t, mode, pulse) {
  if (mode === 'disp' || (pulse > 0 && mode === 'step')) {
    const sd = stepData(t);
    if (sd && i < sd.n) { const c = heat((dq[sd.a + i] - sd.lo) / Math.max(1, sd.hi - sd.lo)); if (mode === 'disp') return c; const b = viridis(i / Math.max(1, nPts - 1)); return b.map((x, k) => Math.round(x + (c[k] - x) * pulse)); }
    if (mode === 'disp') return i === t ? [255, 255, 255] : [55, 55, 62];
  }
  if (mode === 'derr') { const sd = stepData(t); if (sd && i < sd.n) return diverge(eq[sd.a + i] / 127); return i === t ? [255, 255, 255] : [55, 55, 62]; }
  if (mode === 'nov' && novRank) return viridis(novRank[i]);
  return viridis(i / Math.max(1, nPts - 1));
}

// ---- camera and drawing
const cv = $('spcv'), im = $('spimg');
let curSrc = '';
const setSrc = s => { if (s !== curSrc) { curSrc = s; im.src = s; } };
let yaw = 0.6, pitch = 0.35, zoom = 1, pulseT0 = -1, lastCur = -1, hoverI = -1, proj = null, flyT0 = -1;
function prepCv() { const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1; cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d); return [cv.getContext('2d'), r.width, r.height, d]; }
function project(x, y, z, w, h) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x + sy * z, z1 = -sy * x + cy * z, y1 = cp * y - sp * z1, z2 = sp * y + cp * z1;
  const f = 2.6 / (2.6 - z2 * 0.9), s = Math.min(w, h) * 0.42 * zoom * f;
  return [w / 2 + x1 * s, h / 2 - y1 * s, z2, f];
}
function drawSpace(now) {
  const t = Math.min(cur, nPts - 1); if (t < 0) return;
  const [g, w, h, d] = prepCv(); g.setTransform(d, 0, 0, d, 0, 0);
  g.fillStyle = '#0e0e10'; g.fillRect(0, 0, w, h);
  const pos = posAt(t), n = Math.min(nPts, t + 1), mode = $('spcol').value;
  const pulse = pulseT0 >= 0 ? Math.max(0, 1 - ((now || performance.now()) - pulseT0) / 1100) : 0;
  // axes
  g.strokeStyle = 'rgba(255,255,255,.08)'; g.lineWidth = 1;
  if (LAY === 'pca') for (const [ax, lab] of [[[1, 0, 0], 'PC1'], [[0, 1, 0], 'PC2'], [[0, 0, 1], 'PC3']]) { const a = project(0, 0, 0, w, h), b = project(ax[0], ax[1], ax[2], w, h); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); g.fillStyle = 'rgba(255,255,255,.25)'; g.font = '10px system-ui'; g.fillText(lab, b[0] + 3, b[1]); }
  proj = new Array(n);
  for (let i = 0; i < n; i++) proj[i] = project(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], w, h);
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => proj[a][2] - proj[b][2]);
  // the last 12 steps through memory, fading
  if ($('sppath').checked) { const a0 = Math.max(0, n - 12); for (let i = a0 + 1; i < n; i++) { const p = proj[i - 1], q = proj[i]; g.strokeStyle = `rgba(255,255,255,${0.04 + 0.3 * (i - a0) / 12})`; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); } }
  for (const i of order) {
    const p = proj[i], c = colourOf(i, t, mode, pulse), rr = (i === t ? 3.6 : 2.1) * p[3] * (mode === 'disp' || mode === 'derr' || pulse > 0 ? 1.15 : 1);
    g.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${i === t ? 1 : 0.85})`; g.beginPath(); g.arc(p[0], p[1], rr, 0, 7); g.fill();
  }
  const pt = proj[t]; g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.arc(pt[0], pt[1], 8 + 10 * pulse, 0, 7); g.stroke();
  if (hoverI >= 0 && hoverI < n) { const p = proj[hoverI]; g.strokeStyle = '#eb6834'; g.beginPath(); g.arc(p[0], p[1], 7, 0, 7); g.stroke(); }
  // the image of this step at its point (unless the full view is flying it in)
  const im = $('spimg');
  if ($('spthumb').checked && flyT0 < 0) { const sz = fsOn() ? 96 : 56; im.style.display = 'block'; setSrc('tiles/' + TT[t] + '.jpg'); im.style.width = im.style.height = sz + 'px'; im.style.left = (pt[0] + 12) + 'px'; im.style.top = (pt[1] - sz - 8) + 'px'; im.style.position = fsOn() ? 'fixed' : 'absolute'; if (!fsOn()) { im.style.left = (pt[0] + 12) + 'px'; im.style.top = (pt[1] - sz - 8 + cv.offsetTop) + 'px'; } }
  else if (flyT0 < 0) im.style.display = 'none';
  // legend
  const row = stepRow[t], md = row !== undefined ? SP.mean_disp[row] : null;
  const leg = { step: 'colour: when remembered (dark = early, yellow = late)', disp: 'colour: how far this step moved each memory, relative within the step (dark = least, yellow = most)', derr: 'colour: blue = this step lowered the memory\'s error (learned), red = raised it (interference)', nov: 'colour: glance novelty at the choice (rank)' }[mode];
  $('spleg').innerHTML = `step ${t.toLocaleString('en')} · ${n.toLocaleString('en')} memories` + (md !== null && md !== undefined ? ` · this step moved them by ${md.toExponential(1)} on average` : '') + `<br>${leg}`;
  $('spcap').textContent = LAY === 'tsne' ? `t-SNE · ${(100 * SP.tsne.knn).toFixed(0)} % of each memory's 10 nearest kept (chance ${(100 * SP.chance).toFixed(1)} %)` : `PCA · ${(100 * SP.var3).toFixed(0)} % of variance · ${(100 * SP.knn).toFixed(0)} % of 10 nearest kept`;
  drawDisp(t);
}
function drawDisp(t) {
  const c = $('spdisp'), w = c.clientWidth || c.parentElement.clientWidth, h = 70, r = devicePixelRatio || 1;
  c.width = w * r; c.height = h * r; c.style.height = h + 'px'; const g = c.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h);
  const v = SP.mean_disp.map(x => x && x > 0 ? Math.log10(x) : null), f = v.filter(x => x !== null); if (!f.length) return;
  const lo = Math.min(...f), hi = Math.max(...f), L = 40, X = i => L + i / Math.max(1, v.length - 1) * (w - L - 6), Y = x => 6 + (1 - (x - lo) / Math.max(1e-9, hi - lo)) * (h - 18);
  g.strokeStyle = COL.ink; g.lineWidth = 1; g.beginPath(); let st = false; v.forEach((x, i) => { if (x === null) return; st ? g.lineTo(X(i), Y(x)) : g.moveTo(X(i), Y(x)); st = true; }); g.stroke();
  g.fillStyle = COL.muted; g.font = '10px system-ui'; g.textAlign = 'right'; g.fillText('moved', L - 4, 14); g.fillText('(log)', L - 4, 26);
  const row = stepRow[t]; if (row !== undefined) { g.strokeStyle = '#eb6834'; g.beginPath(); g.moveTo(X(row), 2); g.lineTo(X(row), h - 10); g.stroke(); }
}

// ---- interaction
let drag = null;
cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, yaw, pitch]; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e => {
  if (drag) { yaw = drag[2] + (e.clientX - drag[0]) * 0.008; pitch = Math.max(-1.5, Math.min(1.5, drag[3] + (e.clientY - drag[1]) * 0.008)); drawSpace(); return; }
  if (!proj) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let b = -1, bd = 64;
  proj.forEach((p, i) => { const dd = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (dd < bd) { bd = dd; b = i; } });
  if (b !== hoverI) { hoverI = b; drawSpace(); }
  if (b >= 0) showTip(e, `<b>step ${b}</b> · remembered then<br><img src="tiles/${TT[b]}.jpg" style="width:120px;height:120px;display:block;margin-top:4px;image-rendering:pixelated">`); else hideTip();
});
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('pointerleave', () => { hoverI = -1; hideTip(); });
cv.addEventListener('dblclick', () => { yaw = 0.6; pitch = 0.35; zoom = 1; drawSpace(); });
cv.addEventListener('click', () => { if (hoverI >= 0 && !drag) go(hoverI); });
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.3, Math.min(12, zoom * Math.exp(-e.deltaY * 0.0015))); drawSpace(); }, { passive: false });
$('spcol').addEventListener('change', () => drawSpace());
$('splayout').addEventListener('change', () => { setLayout($('splayout').value); drawSpace(); });
$('spthumb').addEventListener('change', () => drawSpace());
$('sppath').addEventListener('change', () => drawSpace());

// ---- the viewer's cursor drives the space; a step forward makes the space answer (the pulse)
const _draw = draw; draw = function () { _draw(); if (cur === lastCur + 1) pulseT0 = performance.now(); lastCur = cur; drawSpace(); };
function anim(now) {
  if ($('sprot').checked && !drag) yaw += 0.0016;
  if ($('sprot').checked || (pulseT0 >= 0 && now - pulseT0 < 1200) || flyT0 >= 0) drawSpace(now);
  requestAnimationFrame(anim);
}
requestAnimationFrame(anim);

// ---- full view: the image appears, shrinks to its place, and the space answers
const fs = $('spfs');
const fsOn = () => fs.classList.contains('fs');
function fsEl() { return document.fullscreenElement || document.webkitFullscreenElement; }
$('spfull').onclick = () => { if (fsEl()) (document.exitFullscreen || document.webkitExitFullscreen).call(document); else (fs.requestFullscreen || fs.webkitRequestFullscreen).call(fs); };
function onFs() { const on = fsEl() === fs; fs.classList.toggle('fs', on); $('spfull').textContent = on ? '✕ leave full view' : '⛶ full view'; if (!on) fs.classList.remove('idle'); setTimeout(() => drawSpace(), 60); }
document.addEventListener('fullscreenchange', onFs); document.addEventListener('webkitfullscreenchange', onFs);
let idleT = null;
fs.addEventListener('mousemove', () => { fs.classList.remove('idle'); clearTimeout(idleT); idleT = setTimeout(() => { if (fsOn() && splay && !$('spctl').matches(':hover')) fs.classList.add('idle'); }, 2200); });
let splay = false, stepT0 = 0, shownSrc = '';
function sPlay() { splay = !splay; $('spplay').textContent = splay ? '❚❚ pause' : '▶ play'; if (splay) { stepT0 = performance.now(); beginStep(); requestAnimationFrame(sTick); } else { flyT0 = -1; im.style.display = 'none'; drawSpace(); } }
$('spplay').onclick = sPlay;
function beginStep() { // the next step: show its image big, centred
  if (cur >= nPts - 1) { sPlay(); return; }
  go(cur + 1); pulseT0 = -1; flyT0 = stepT0 = performance.now();
  setSrc('tiles/' + TT[cur] + '.jpg'); im.style.display = 'block';
}
function sTick(now) {
  if (!splay) return;
  const dur = 1000 / (+$('spspeed').value || 2), u = (now - stepT0) / dur;
  const r = cv.getBoundingClientRect(), big = Math.min(r.width, r.height) * (fsOn() ? 0.62 : 0.7), small = fsOn() ? 96 : 56;
  const p = proj && proj[Math.min(cur, proj.length - 1)], tx = p ? p[0] : r.width / 2, ty = p ? p[1] : r.height / 2;
  const ox = fsOn() ? 0 : r.left - fs.getBoundingClientRect().left, oy = fsOn() ? 0 : r.top - fs.getBoundingClientRect().top;
  im.style.position = fsOn() ? 'fixed' : 'absolute';
  if (flyT0 < 0) { /* landed: the image sits at its point (drawSpace) */ }
  else if (u < 0.45) { // appear, centred, big
    const a = Math.min(1, u / 0.12); im.style.opacity = a; im.style.width = im.style.height = big + 'px';
    im.style.left = (ox + r.width / 2 - big / 2) + 'px'; im.style.top = (oy + r.height / 2 - big / 2) + 'px';
  } else if (u < 0.75) { // shrink and fly to its place in the space
    const v = (u - 0.45) / 0.3, e = v * v * (3 - 2 * v), sz = big + (small - big) * e;
    const cx = r.width / 2 + (tx + 12 + small / 2 - r.width / 2) * e, cy = r.height / 2 + (ty - 8 - small / 2 - r.height / 2) * e;
    im.style.opacity = 1; im.style.width = im.style.height = sz + 'px'; im.style.left = (ox + cx - sz / 2) + 'px'; im.style.top = (oy + cy - sz / 2) + 'px';
  } else if (flyT0 >= 0) { flyT0 = -1; pulseT0 = now; drawSpace(now); } // landed: the space answers (pulse)
  if (u >= 1) { beginStep(); }
  requestAnimationFrame(sTick);
}
window.addEventListener('resize', () => drawSpace());
drawSpace();
})();
</script>
"""


def inject(html: str, data: dict) -> str:
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    add = SCRIPT.replace("__SPACE__", blob).replace("__CARD__", CARD.replace("`", "\\`"))
    i = html.rindex("</body>")
    return html[:i] + add + html[i:]
