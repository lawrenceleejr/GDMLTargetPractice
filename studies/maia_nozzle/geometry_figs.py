"""Drawings of the nozzle itself: longitudinal sections and transverse cross
sections, k4geo against the optimised tip, from the same polycones that are
written to GDML (nozzle.py / shape.py), so what is drawn is what was simulated.

    python3 geometry_figs.py [--tip e030] [--png-dir DIR]

One panel per file (PDF in figures/, plus PNG copies when --png-dir is given).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Wedge  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
plt.style.use(str(HERE / "tufte.mplstyle"))
import nozzle as nzm  # noqa: E402
import shape  # noqa: E402

W_COL = "#5E6472"      # tungsten alloy
BCH_COL = "#A9C3D6"    # borated polyethylene
BE_COL = "#C4A46A"     # beryllium beam pipe
INK = "#1F1F1F"
GREY = "#9A9A9A"
ACCENT = "#C44E52"
OUT = HERE / "figures"


# ------------------------------------------------------------ geometry
def parts(tip: shape.Tip):
    """(name, material, planes) for the +z nozzle: the tip block + the fixed
    k4geo layered blocks, exactly as shape.gdml(tip) writes them."""
    out = [("tip", "W", tip.polycone())]
    for name, (mat, planes) in shape._fixed_blocks().items():
        out.append((name, "W" if mat == "Tungsten_Alloy" else "BCH", planes))
    return out


def radii_at(tip: shape.Tip, z):
    """[(rmin, rmax, material)] of every solid crossed at depth z (cm)."""
    rings = []
    for _, mat, planes in parts(tip):
        zs = [p[0] for p in planes]
        if not (zs[0] <= z <= zs[-1]):
            continue
        # piecewise-linear in z; a repeated z is a step, take the side past z
        for (z0, a0, b0), (z1, a1, b1) in zip(planes, planes[1:]):
            if z0 <= z <= z1 and z1 > z0:
                f = (z - z0) / (z1 - z0)
                rings.append((a0 + f * (a1 - a0), b0 + f * (b1 - b0), mat))
                break
    return sorted(rings)


def _poly(planes, sign=1.0):
    """Closed outline of a polycone's half-section (z, r) on one side."""
    top = [(z, sign * b) for z, a, b in planes]
    bot = [(z, sign * a) for z, a, b in reversed(planes)]
    return top + bot


def _clip(planes, zmax):
    """The planes up to zmax, with an interpolated plane at zmax."""
    out = []
    for (z0, a0, b0), (z1, a1, b1) in zip(planes, planes[1:]):
        if z0 > zmax:
            break
        out.append((z0, a0, b0))
        if z1 > zmax > z0:
            f = (zmax - z0) / (z1 - z0)
            out.append((zmax, a0 + f * (a1 - a0), b0 + f * (b1 - b0)))
            return out
    if planes[-1][0] <= zmax:
        out.append(planes[-1])
    return out


def _draw_section(ax, tip, zmax):
    for _, mat, planes in parts(tip):
        planes = _clip(planes, zmax)
        if len(planes) < 2:
            continue
        col = W_COL if mat == "W" else BCH_COL
        for s in (1.0, -1.0):
            ax.add_patch(Polygon(_poly(planes, s), closed=True, facecolor=col,
                                 edgecolor="none", lw=0))
    zb = shape.Z_PIPE_IN
    for s in (1.0, -1.0):
        ax.add_patch(Polygon([(0, s * 2.3), (zb, s * 2.3), (zb, s * 2.4), (0, s * 2.4)],
                             closed=True, facecolor=BE_COL, edgecolor="none"))
    ax.axhline(0, color=GREY, lw=0.4, ls=(0, (6, 3)))


def _save(fig, name, png_dir):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    if png_dir:
        fig.savefig(Path(png_dir) / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


# ------------------------------------------------------------ figures
def full_section(tip, png_dir):
    """One nozzle, IP at the left, true to scale."""
    fig, ax = plt.subplots(figsize=(10.0, 2.55))
    _draw_section(ax, tip, 595.0)
    ax.set_xlim(0, 600)
    ax.set_ylim(-60, 60)
    ax.set_aspect("equal")
    ax.set_xlabel("distance from the interaction point, z [cm]")
    ax.set_ylabel("r [cm]")
    ax.set_yticks([-50, 0, 50])
    ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax.spines["left"].set_bounds(-50, 50)
    ax.spines["bottom"].set_bounds(0, 600)
    # direct labels
    ax.annotate("tungsten-alloy core", (420, 20), color="white", fontsize=8, ha="center")
    ax.annotate("borated polyethylene", (480, 40.5), xytext=(330, 52), color=INK, fontsize=8,
                ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
    ax.annotate("tungsten cladding", (520, 49.5), xytext=(470, 58), color=INK, fontsize=8,
                ha="center", va="bottom", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
    ax.annotate("bore, 3 to 18 mm radius: the thin line on the axis", (300, 0.8), xytext=(300, -14),
                color="white", fontsize=8, ha="center")
    ax.plot([0, 110, 110, 0], [-19, -19, 19, 19], color=ACCENT, lw=0.8)
    ax.annotate("next: the first 110 cm, radius stretched", (112, -19), xytext=(115, -40),
                color=ACCENT, fontsize=8, ha="left")
    _save(fig, "geom_full_section", png_dir)


def tip_channel(tip, name, label, png_dir, r_max=2.6):
    """The bore channel, z = 0-110 cm, radial axis stretched."""
    fig, ax = plt.subplots(figsize=(10.0, 2.35))
    _draw_section(ax, tip, 110.0)
    ax.set_xlim(0, 110)
    ax.set_ylim(-r_max, r_max)
    ax.set_xlabel("z [cm]")
    ax.set_ylabel("r [cm]")
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.spines["left"].set_bounds(-2, 2)
    ax.spines["bottom"].set_bounds(0, 110)
    _save(fig, name, png_dir)


def xsec(tip, z, name, png_dir, extent=None):
    """Transverse cross section at depth z, to scale (each panel its own
    scale: `extent` cm half-width; default = the outer radius)."""
    rings = radii_at(tip, z)
    fig, ax = plt.subplots(figsize=(1.6, 1.6))
    r_out = max((b for _, b, _ in rings), default=0.0)
    R = extent or max(r_out, 1.0) * 1.04
    if not rings:
        ax.add_patch(Circle((0, 0), shape.r_out(z), facecolor="none", edgecolor=GREY,
                            lw=0.8, ls=(0, (3, 2))))
    for a, b, mat in rings:
        ax.add_patch(Wedge((0, 0), b, 0, 360, width=b - a,
                           facecolor=W_COL if mat == "W" else BCH_COL, edgecolor="none"))
    if z < shape.Z_PIPE_IN:
        ax.add_patch(Wedge((0, 0), 2.4, 0, 360, width=0.1, facecolor=BE_COL, edgecolor="none"))
        R = max(R, 2.5)
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect("equal")
    ax.axis("off")
    _save(fig, name, png_dir)
    return rings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip", default="e030")
    ap.add_argument("--png-dir", default=None)
    a = ap.parse_args()
    ev = json.loads((HERE / "results" / "bo_evals.json").read_text())
    opt = shape.Tip(**next(e for e in ev if e["tag"] == a.tip)["tip"])
    k4 = shape.Tip()
    full_section(k4, a.png_dir)
    tip_channel(k4, "geom_tip_k4geo", "k4geo MAIA_v0", a.png_dir)
    tip_channel(opt, "geom_tip_opt", f"optimised ({a.tip})", a.png_dir)
    table = {}
    for z in (10, 15, 30, 50, 75, 95):
        for t, tag in ((k4, "k4geo"), (opt, "opt")):
            ext = max(shape.r_out(z), 2.5 if z < shape.Z_PIPE_IN else 0.0) * 1.04
            rings = xsec(t, z, f"xsec_{tag}_z{z}", a.png_dir, extent=ext)
            table[f"{tag}_z{z}"] = [(round(x, 3), round(y, 3), m) for x, y, m in rings]
    table["layers_z300"] = xsec(k4, 300, "xsec_layers_z300", a.png_dir)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
