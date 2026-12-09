"""One step of the wanderer, drawn from a real logged step (for the class presentation, 2026-11-25).

Everything shown comes from the logs of a dry run (runs/landsat1/dryrun/curious/<walk>/): the nine offers at their logged bearings, their
interest and choice probability, the drawn offer, the chosen tile's crop novelties, the radius and the drive. Tiles are read through
the store's one view (data.landsat1_store.render), fetched from Planetary Computer if not cached.

The dry runs offered the time offer whenever a later pass existed (q = 1); generation 1 thins it to q = 0.10. The caption says so.

    python analysis/presentation/wanderer_step.py [--walk w001] [--step 88] [--out notes/presentation/wanderer_step.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent.compass import radius  # noqa: E402
from data.landsat1_store import Landsat1ClockStore  # noqa: E402

BG, INK, MUTED, FAINT = "#FAF9F6", "#1F1F1F", "#6B6B6B", "#D9D6CF"
CHOSEN, BEST, TIME = "#E4572E", "#3A3A3A", "#2F7FB5"
FONT = "Avenir Next"


def date(day: float) -> str:
    return pd.Timestamp("1970-01-01") + pd.Timedelta(days=float(day))


def show(ax, img, cx, cy, s, edge=None, lw=0.0, z=3):
    ax.imshow(img, extent=(cx - s, cx + s, cy - s, cy + s), zorder=z, interpolation="lanczos")
    if edge:
        ax.add_patch(mpatches.Rectangle((cx - s, cy - s), 2 * s, 2 * s, fill=False, ec=edge, lw=lw, zorder=z + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", default="w001")
    ap.add_argument("--step", type=int, default=88)
    ap.add_argument("--out", default=str(ROOT / "notes/presentation/wanderer_step.png"))
    a = ap.parse_args()

    run = ROOT / "runs/landsat1/dryrun/curious" / a.walk
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    c = pd.read_parquet(run / "candidates.parquet")
    s = pd.read_parquet(run / "steps.parquet").set_index("step")
    cr = pd.read_parquet(run / "crops.parquet")
    cc = c[c.step == a.step].reset_index(drop=True)
    st, prev = s.loc[a.step], s.loc[a.step - 1]
    here_key = int(prev.image_key)
    comp = cc[cc.kind == "compass"].reset_index(drop=True)
    tim = cc[cc.kind == "time"].reset_index(drop=True)
    ch = cc[cc.chosen].iloc[0]
    best = cc.loc[cc.p.idxmax()]
    T = float(cfg["temperature"])

    S = Landsat1ClockStore(workers=8)
    keys = [here_key] + [int(k) for k in cc.image_key]
    tiles, fail, _ = S.get_many(keys, timeout=180)
    assert not fail, f"tiles not fetched: {fail}"

    plt.rcParams.update({"font.family": FONT, "text.color": INK, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11})
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG)
    LS = 1.05  # Avenir Next sets wide lines; tighten every multi-line text

    def num(v: float) -> str:
        return f"{v:+.2f}".replace("-", "\u2212")

    def txt(x, y, s, **k):
        k.setdefault("linespacing", LS)
        return fig.text(x, y, s, **k)

    # -- title ------------------------------------------------------------------------------------------------------------
    txt(0.03, 0.945, "How a wanderer takes one step", fontsize=26, weight="demibold")
    txt(0.03, 0.912, f"A real step from the logs: a curious wanderer at step {a.step}, its clock at {date(ch.clock_day):%-d %B %Y}, in the Sahara "
        f"of southern Algeria ({prev.lat:.1f}° N, {prev.lon:.1f}° E). Landsat 1, false colour (near-infrared / red / green).",
        fontsize=12, color=MUTED)

    # -- left: the horizon ------------------------------------------------------------------------------------------------
    ax = fig.add_axes((0.01, 0.04, 0.54, 0.85))
    ax.set_xlim(-1.85, 1.75), ax.set_ylim(-1.62, 1.55), ax.set_aspect("equal"), ax.axis("off")
    R, s_off, s_here = 1.0, 0.25, 0.30
    ax.add_patch(mpatches.Circle((0, 0), R, fill=False, ls=(0, (4, 4)), ec=FAINT, lw=1.4, zorder=1))
    for _, o in comp.iterrows():
        b = np.radians(o.bearing)
        x, y = R * np.sin(b), R * np.cos(b)
        is_ch, is_best = bool(o.chosen), o.image_key == best.image_key
        ax.plot([0.0, x], [0.0, y], color=CHOSEN if is_ch else FAINT, lw=1.0, zorder=2)
        show(ax, tiles[int(o.image_key)], x, y, s_off, edge=CHOSEN if is_ch else (INK if is_best else "white"), lw=4 if is_ch else (2.5 if is_best else 1))
        if abs(x) >= 0.3:  # beside the tile
            lx, ly, ha, va = x + np.sign(x) * (s_off + 0.05), y, ("left" if x > 0 else "right"), "center"
        else:  # above or below it
            lx, ly, ha, va = x, y + np.sign(y) * (s_off + 0.04), "center", ("bottom" if y > 0 else "top")
        lab = f"interest {num(o.I)}\np = {o.p:.2f}"
        if is_ch:
            lab += "\ndrawn"
        elif is_best:
            lab += "\nmost interesting"
        ax.text(lx, ly, lab, ha=ha, va=va, fontsize=10.5, color=CHOSEN if is_ch else INK,
                weight="demibold" if (is_ch or is_best) else "normal", linespacing=LS, zorder=5)
    b = np.radians(ch.bearing)  # the arrow of the drawn offer
    ax.annotate("", xy=(np.sin(b) * (R - s_off * 1.25), np.cos(b) * (R - s_off * 1.25)), xytext=(np.sin(b) * s_here * 1.25, np.cos(b) * s_here * 1.25),
                arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.4", color=CHOSEN, lw=3, shrinkA=0, shrinkB=0), zorder=6)
    show(ax, tiles[here_key], 0, 0, s_here, edge=INK, lw=2.5, z=4)
    ax.text(0, -s_here - 0.03, "here", ha="center", va="top", fontsize=12, weight="demibold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none"))
    ax.annotate("", xy=(-1.72, 1.50), xytext=(-1.72, 1.22), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))
    ax.text(-1.66, 1.36, "N", ha="left", va="center", fontsize=11, color=MUTED, weight="demibold")
    ang = np.radians(-118)
    ax.text(np.cos(ang) * 0.62, np.sin(ang) * 0.62, f"r = {st.r_km:.0f} km", fontsize=10.5, color=MUTED, ha="center", va="center",
            zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none"))
    if len(tim):  # the time offer: the same place at its next pass
        t = tim.iloc[0]
        tx, ty, ts = -1.58, -1.36, 0.22
        show(ax, tiles[int(t.image_key)], tx, ty, ts, edge=CHOSEN if t.chosen else TIME, lw=2.5)
        from matplotlib.path import Path as MPath
        P0, P3 = (-0.16, -s_here - 0.01), (tx + ts + 0.015, ty + ts - 0.01)
        cpath = MPath([P0, (-0.33, -0.78), (-0.62, -1.12), P3], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        ax.add_patch(mpatches.FancyArrowPatch(path=cpath, arrowstyle="-|>,head_length=0.6,head_width=0.3", color=TIME, lw=1.8,
                                              ls=(0, (3, 3)), zorder=2.5, mutation_scale=12))
        wait = int(t.day - t.clock_day)
        ax.text(tx + ts + 0.06, ty - 0.05, f"9th offer: stay here\nand wait {wait} days\nfor the next pass\ninterest {num(t.I)}, p = {t.p:.2f}",
                ha="left", va="center", fontsize=10.5, color=TIME, linespacing=LS)

    # -- right: the procedure ---------------------------------------------------------------------------------------------
    X0 = 0.575
    NUM_DX = 0.026

    def head(x, y, n, title, body, body_dy=0.034):
        txt(x, y, n, fontsize=20, weight="bold", color=CHOSEN, va="top")
        txt(x + NUM_DX, y - 0.003, title, fontsize=15, weight="demibold", va="top")
        txt(x + NUM_DX, y - body_dy, body, fontsize=11, color=MUTED, va="top", linespacing=1.12)

    head(X0, 0.885, "1", "The world makes offers",
         "Eight places at the same distance r, in eight directions (the compass turns at random).\n"
         "Each is shown as the satellite saw it closest to the wanderer's own clock, so moving\n"
         "sideways never moves the clock. A ninth offer: stay and wait for the next pass, which\n"
         "moves the clock on (in generation 1 it is offered on about 1 step in 10).")

    head(X0, 0.725, "2", "Two eyes look at every offer",
         "Each eye is a small neural network grown from random weights, with its own memory.")
    img = tiles[int(ch.image_key)]
    sz, gx = 0.098, X0 + NUM_DX
    w = sz * 9 / 16
    y_img = 0.555
    ax_g = fig.add_axes((gx, y_img, w, sz))
    glance = np.asarray(Image.fromarray(img).resize((32, 32), Image.Resampling.BOX).resize((256, 256), Image.Resampling.NEAREST))
    ax_g.imshow(glance), ax_g.axis("off")
    ax_k = fig.add_axes((gx + w + 0.035, y_img, w, sz))
    ax_k.imshow(img), ax_k.axis("off")
    for v in (64, 128, 192):
        ax_k.axhline(v - 0.5, color="white", lw=0.8, alpha=0.85), ax_k.axvline(v - 0.5, color="white", lw=0.8, alpha=0.85)
    k_top = int(cfg.get("novelty_topk", 4))
    for _, q in cr[(cr.step == a.step) & (cr.tile_idx == ch.image_key)].nlargest(k_top, "n").iterrows():
        ax_k.add_patch(mpatches.Rectangle((q.x + 1.5, q.y + 1.5), 61, 61, fill=False, ec=CHOSEN, lw=2))
    txt(gx + w / 2, y_img - 0.008, "the glance:\nthe whole tile, coarse", ha="center", va="top", fontsize=9.5, color=MUTED)
    txt(gx + w * 1.5 + 0.035, y_img - 0.008, f"the grid: 16 crops, fine;\nthe {k_top} most novel count", ha="center", va="top", fontsize=9.5, color=MUTED)
    fx = gx + 2 * w + 0.065
    txt(fx, y_img + sz, "interest of the drawn offer =", fontsize=11.5, va="top", weight="demibold")
    rows = [("novelty to the glance", ch.n_glance_z), ("novelty to the grid", ch.n_z), ("learning progress", ch.g_z)]
    dy = 0.027
    for i, (lab, v) in enumerate(rows):
        yy = y_img + sz - 0.032 - i * dy
        txt(fx, yy, ("+ " if i else "   ") + lab, fontsize=11, va="top")
        txt(fx + 0.19, yy, num(v), fontsize=11, va="top", ha="right")
    yy = y_img + sz - 0.032 - 3 * dy + 0.002
    fig.add_artist(plt.Line2D([fx, fx + 0.19], [yy, yy], color=MUTED, lw=0.8))
    txt(fx, yy - 0.006, "= interest", fontsize=11, va="top", color=CHOSEN, weight="demibold")
    txt(fx + 0.19, yy - 0.006, num(ch.I), fontsize=11, va="top", ha="right", color=CHOSEN, weight="bold")
    txt(fx, yy - 0.042, "Each term is scored against the wanderer's\nown recent experience. Nothing rewards a\nkind of terrain, a place or a date.",
        fontsize=9.5, va="top", color=MUTED, linespacing=1.12)

    y34 = 0.415
    head(X0, y34, "3", "It draws one offer by lot",
         f"Higher interest, better odds\n(p grows with exp(interest / {T:g})).\nThe most interesting offer had\np = {best.p:.2f}; the lot fell on p = {ch.p:.2f}.")
    axp = fig.add_axes((X0 + NUM_DX + 0.005, 0.115, 0.15, 0.13), facecolor=BG)
    order = cc.sort_values("p", ascending=False).reset_index(drop=True)
    cols = [CHOSEN if r.chosen else (TIME if r.kind == "time" else "#B9B4AA") for _, r in order.iterrows()]
    axp.bar(np.arange(len(order)), order.p, color=cols, width=0.72)
    axp.set_ylim(0, 1), axp.set_yticks([0, 0.5, 1]), axp.set_xticks([])
    axp.tick_params(labelsize=8.5, length=2)
    for k in ("top", "right"):
        axp.spines[k].set_visible(False)
    axp.set_xlabel("the nine offers, by p", fontsize=9, color=MUTED, labelpad=3)
    axp.set_ylabel("p", fontsize=9, color=MUTED)
    i_ch = int(np.flatnonzero(order.chosen.to_numpy())[0])
    axp.annotate("drawn", xy=(i_ch, order.p[i_ch] + 0.02), xytext=(i_ch + 1.6, 0.55), fontsize=9.5, color=CHOSEN, weight="demibold",
                 arrowprops=dict(arrowstyle="-", color=CHOSEN, lw=1))

    X4 = X0 + 0.215
    head(X4, y34, "4", "It learns, and sets\nthe next distance",
         "The eyes train on the new tile.\nWhen interest falls below its\nlong-run level (boredom), the\nnext offers lie further away.",
         body_dy=0.066)
    axr = fig.add_axes((X4 + NUM_DX + 0.03, 0.115, 0.145, 0.13), facecolor=BG)
    rmin, rmax, dlt = float(cfg["radius_min_km"]), float(cfg["radius_max_km"]), float(cfg["radius_delta"])
    dd = np.linspace(-0.4, 0.15, 300)
    axr.plot(dd, [radius(v, rmin, rmax, dlt) for v in dd], color=INK, lw=1.8)
    axr.set_yscale("log"), axr.minorticks_off()
    axr.set_yticks([15, 100, 2000]), axr.set_yticklabels(["15", "100", "2,000"])
    axr.scatter([prev.drive_d], [st.r_km], color=CHOSEN, s=40, zorder=5)  # the radius of step t is set by the drive after step t-1
    axr.annotate(f"now: {st.r_km:.0f} km", xy=(prev.drive_d, st.r_km), xytext=(prev.drive_d + 0.04, st.r_km * 2.2), fontsize=9.5,
                 color=CHOSEN, weight="demibold", ha="left")
    axr.set_xticks([-0.25, 0]), axr.set_xticklabels(["bored", "engaged"]), axr.tick_params(labelsize=8.5, length=2)
    axr.set_ylabel("r (km)", fontsize=9, color=MUTED), axr.set_xlabel("drive", fontsize=9, color=MUTED, labelpad=2)
    for k in ("top", "right"):
        axr.spines[k].set_visible(False)

    txt(X0, 0.055, "Then the same again from the new tile, until the clock reaches the end of the archive.",
        fontsize=11, va="top", color=INK)
    txt(0.03, 0.018, f"Data: dry run {a.walk}, step {a.step} (runs/landsat1/dryrun/curious/{a.walk}). In the dry runs the ninth offer came whenever a later pass existed; "
        f"in generation 1 it is thinned to q = 0.10. Distances drawn schematically; directions, interest and p as logged.",
        fontsize=8.5, color=MUTED)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG)
    print(out)


if __name__ == "__main__":
    main()
