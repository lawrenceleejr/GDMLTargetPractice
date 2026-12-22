"""Figures drawn for the talk, from the same geometry classes the simulation
uses (Tufte style, one panel per PDF).

    python3 deck_figs.py     # rejected_bores, tagger_layout, eta_cones, tagger_walls
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
plt.style.use(str(HERE / "tufte.mplstyle"))
import eta_scan  # noqa: E402
import nozzle as nzm  # noqa: E402
import occupancy as occ  # noqa: E402
import round2 as r2  # noqa: E402
import tagger  # noqa: E402
import vbf_muons  # noqa: E402
from geometry_figs import BCH_COL, W_COL  # noqa: E402
from tufte_helpers import save_pdf, spines_to_data_range  # noqa: E402

OUT = HERE / "figures"
GREY, INK, BLUE, RED, PURPLE = "#777777", "#1f1f1f", "#4c72b0", "#c44e52", "#8172b2"


def rejected_bores():
    """Bore radius of e030 and of the two round-2 shapes that cut the beam."""
    ev = {e["tag"]: e for e in r2._evals()}
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    zz = np.linspace(15, 200, 400)
    ax.fill_between(zz, 0, [nzm.stay_clear(z) for z in zz], color="#ececec", lw=0)
    ax.annotate("5-sigma beam", (197, 0.16), color=GREY, fontsize=9, ha="right", va="center")
    for tag, col, lab, at in (("r001", INK, "e030", 75),
                              ("r016", RED, "r016", 75), ("r019", BLUE, "r019", 50)):
        b = r2.to_tip(np.array(ev[tag]["u"])).bore()
        z, r = np.array([p[0] for p in b]), np.array([p[1] for p in b])
        ax.plot(z, r, color=col, lw=1.1)
        ax.annotate(lab, (at, np.interp(at, z, r)), xytext=(0, 4), textcoords="offset points",
                    color=col, fontsize=9.5, ha="center")
        if tag != "r001":
            rr = np.interp(zz, z, r)
            cut = rr < np.array([nzm.stay_clear(v) for v in zz]) - 1e-6
            ax.plot(np.where(cut, zz, np.nan), rr, color=col, lw=3.2, solid_capstyle="butt")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 2.0)
    ax.set_xlabel("distance from the IP, z [cm]")
    ax.set_ylabel("bore radius [cm]")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "rejected_bores")
    plt.close(fig)


def _ray(ax, e, rmax, **kw):
    t = math.tan(math.radians(eta_scan.theta(e)))
    z = min(595.0, rmax / t)
    ax.plot([0, z / 100], [0, z * t], **kw)
    return z / 100, z * t


def tagger_layout(wall=5.0):
    """Section of the hollow nozzle with five tracking planes, and the muon
    directions that cross at least three of them."""
    import shape
    import hp_check
    back = nzm.Nozzle(cavity={"z0": 150.0, "z1": 560.0, "wall_in": wall, "wall_out": 0.0,
                              "fill": "Vacuum"}).validate()
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    z = np.linspace(100, 595, 991)
    core = np.array([back.core_out(v) for v in z])
    bore = np.array([back.r_bore(v) for v in z])
    for name, (mat, planes) in back.polycones().items():
        pz, a, b = (np.array([p[k] for p in planes]) for k in range(3))
        col = {"Tungsten_Alloy": W_COL, "BCH2": BCH_COL}.get(mat)
        if col is None:
            continue
        if name == "NozzleW":                 # the tip is e030's, drawn below
            keep = pz >= 100.0
            pz, a, b = pz[keep], a[keep], b[keep]
        ax.fill(np.r_[pz, pz[::-1]] / 100, np.r_[b, a[::-1]], color=col, lw=0)
    tip = hp_check.e030().polycone()
    pz, a, b = (np.array([p[k] for p in tip]) for k in range(3))
    ax.fill(np.r_[pz, pz[::-1]] / 100, np.r_[b, a[::-1]], color=W_COL, lw=0)
    for zt in tagger.PLANES:
        ax.plot([zt / 100] * 2, [np.interp(zt, z, bore) + wall, np.interp(zt, z, core)],
                color=RED, lw=1.6, solid_capstyle="butt")
    lo, hi = eta_scan.tagger_reach(wall, tagger.PLANES)
    for e in (lo, hi):
        x, y = _ray(ax, e, 60, color=INK, lw=0.7)
        ax.annotate(rf"$|\eta|$ = {e:.1f}", (x, y), xytext=(4, 0), textcoords="offset points",
                    fontsize=9, va="center", annotation_clip=False)
    ax.annotate("five silicon planes", (1.72, 11.8), xytext=(0.25, 33), textcoords="data",
                color=RED, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=RED, lw=0.5))
    ax.annotate("tungsten", (0.62, 5.2), color="white", fontsize=9, ha="center", va="center")
    ax.annotate("borated polyethylene", (3.55, back.liner_out(355) - 0.5 * back.liner_t(355)),
                color=INK, fontsize=8.5, ha="center", va="center", rotation=_slope(ax, back))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 58)
    ax.set_xlabel("distance from the IP, z [m]")
    ax.set_ylabel("r [cm]")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "tagger_layout")
    plt.close(fig)


def _slope(ax, back):
    d = (back.core_out(450) - back.core_out(300)) / 1.5              # cm per m
    return math.degrees(math.atan(d * (2.9 / 58) / (7.2 / 6)))


def eta_cones():
    """Outer surfaces tried for the main detector's reach, and the ECAL
    endcap that would have to follow."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    z = np.r_[0.0, 100.0, 595.0]
    k4 = nzm.Nozzle()
    ax.plot(z / 100, [0, k4.r_out(100), k4.r_out(595)], color=INK, lw=1.2)
    ax.annotate("2.44", (1.6, k4.r_out(160)), fontsize=8.5, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.8))
    ax.annotate("k4geo", (1.0, k4.r_out(100)), xytext=(-4, 4), textcoords="offset points",
                fontsize=9, ha="right")
    ax.annotate(r"number on each line: largest $|\eta|$" "\nseen past the nozzle", (0.05, 34),
                fontsize=8.5, color=GREY)
    for e in eta_scan.ETAS:
        nz = eta_scan.nozzle(e)
        ax.plot(z / 100, [0, nz.r_out(100), nz.r_out(595)], color=BLUE, lw=0.9)
        ax.annotate(f"{e:.1f}", (1.6, nz.r_out(160)), color=BLUE, fontsize=8.5, ha="center",
                    va="center", bbox=dict(fc="white", ec="none", pad=0.8))
    ez, er = occ.ECAL_E["zmin"] / 1000, occ.ECAL_E["rmin"] / 10      # mm -> m, cm
    ax.plot([ez, ez], [er, 40], color=RED, lw=2.5, solid_capstyle="butt")
    ax.annotate("ECAL endcap\nstops at 2.70", (ez, 40), xytext=(8, 0), textcoords="offset points",
                color=RED, fontsize=9, va="top")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 40)
    ax.set_xlabel("distance from the IP, z [m]")
    ax.set_ylabel("r [cm]")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "eta_cones")
    plt.close(fig)


def tagger_walls():
    """Fraction of Higgs-fusion muons crossing >= 3 planes against the wall."""
    s = vbf_muons.load()["h"]
    walls = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])
    f = [vbf_muons.fraction(s, *eta_scan.tagger_reach(w, tagger.PLANES)) for w in walls]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(walls, f, "o-", color=INK, ms=3.5, lw=0.8)
    for w, v in zip(walls, f):
        if w in (1.0, 2.0, 3.0, 5.0):
            ax.annotate(f"{100 * v:.0f}%", (w, v), xytext=(4, 4), textcoords="offset points",
                        fontsize=9)
    ax.set_xlim(0.8, 5.4)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("tungsten left around the bore [cm]")
    ax.set_ylabel("Higgs-fusion muons that cross\nthree planes, fraction")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "tagger_walls")
    plt.close(fig)
    return dict(zip(walls.tolist(), f))


if __name__ == "__main__":
    rejected_bores()
    tagger_layout()
    eta_cones()
    print(tagger_walls())
