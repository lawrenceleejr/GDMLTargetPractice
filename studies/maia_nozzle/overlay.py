"""The two bores laid over each other, where the spray that arrives at 2 m first touches each, and how much
tungsten is left between that spot and the detector. No showers here: only the first contact, field on.

    python3 overlay.py contacts [n10uy]
    python3 overlay.py OUT.png [n10uy]
"""
import sys

import numpy as np
import pandas as pd

import leak_totals as LT
import narrow
import nozzle as nzm
import poly
import pool as P
import standard_figs as sf
from hepmc_io import read_events

K4, B = nzm.Nozzle(), 5.0
Z = np.arange(-199.5, 199.6, 0.5)


def spray():
    """Everything at z = -2 m: position [cm], direction, charge, energy [MeV], weight per decay."""
    rows = []
    for f, w in (("pool.hepmc", 1 / P.FACTOR), ("rest.hepmc", 1.0)):
        for e in read_events(P.OUT / f):
            for p in e["particles"]:
                if abs(p["pdg"]) in (11, 22) and p["pz"] > 0 and p["e"] > 1:
                    rows.append((p["x"] / 10, p["y"] / 10, p["z"] / 10, p["px"], p["py"], p["pz"], {11: -1, -11: 1, 22: 0}[p["pdg"]], p["e"], w / 2000))
    return np.array(rows).T


def first(s, bore, outer, tip):
    """z of the first contact with a nozzle whose bore is r = bore(|z|) from |z| = tip on; nan: none before 2 m."""
    x, y, z, px, py, pz, q, e, _ = s
    out = np.full(len(x), np.nan)
    for zz in Z:
        d = zz - z
        k = 0.299792458 * B * q / 100 / (pz / 1e3)                     # turning angle per cm along z
        a = k * d
        with np.errstate(divide="ignore", invalid="ignore"):
            sn, cs = np.where(np.abs(a) > 1e-9, np.sin(a) / k, d), np.where(np.abs(a) > 1e-9, (1 - np.cos(a)) / k, 0)
        X, Y = x + (px * sn + py * cs) / pz, y + (py * sn - px * cs) / pz
        r = np.hypot(X, Y)
        if abs(zz) >= tip:
            hit = np.isnan(out) & (d >= 0) & (r > bore(abs(zz)))
            out[hit] = zz
    return out


def contacts(name="n10uy"):
    t = narrow.tip(name)
    N = {"k4geo": (lambda z: float(K4.r_bore(z)), 6.0), "new": (lambda z: float(nzm._interp(t.points, z)), t.points[0][0])}
    s = spray()
    for k, (b, z0) in N.items():
        f = first(s, b, None, z0)
        i = lambda a, c: (s[7] * s[8] / 1e3)[(f >= a) & (f < c)].sum()
        print(k, "GeV per decay first touching: upstream 2 m-62 cm %.2f, 62-24 %.3f, 24-0 %.4f | downstream 0-24 %.3f, 24-44 %.3f, 44-62 %.3f, 62-110 %.2f, 110-200 %.2f, none %.2f" % (
            i(-200, -62), i(-62, -24), i(-24, 0), i(0, 24), i(24, 44), i(44, 62), i(62, 110), i(110, 201), (s[7] * s[8] / 1e3)[np.isnan(f)].sum()), flush=True)


def draw(png, name="n10uy", names=("k4geo_r", "n10uy_r")):
    plt, t = sf.plt, narrow.tip(name)
    zk = np.r_[6.0, np.arange(6.5, 120, 0.5)]
    zn = np.unique(np.r_[[p[0] for p in t.points if p[0] < 120], np.arange(24.5, 120, 0.5)])
    ko, kb = np.array([K4.r_out(z) for z in zk]), np.array([K4.r_bore(z) for z in zk])
    no, nb = np.array([t.outer(z) for z in zn]), np.array([nzm._interp(t.points, z) for z in zn])
    G, R = "0.45", "#C44E52"
    f, (a, b, c) = plt.subplots(3, 1, figsize=(8.2, 8.6), sharex=True, gridspec_kw={"height_ratios": [2.0, 2.2, 1.5], "hspace": 0.3})
    for ax in (a, b):
        ax.fill_between(zk, kb, ko, color="0.88", lw=0)
        cut = np.array([nzm._interp(t.points, z) if z >= zn[0] else 99 for z in zk])
        ax.fill_between(zk, kb, np.minimum(np.maximum(cut, kb), ko), color="#F0C9CA", lw=0)
        ax.plot(np.r_[zk[0], zk], np.r_[ko[0], kb], color=G, lw=1.2)
        ax.plot(zk, ko, color=G, lw=1.2)
        ax.plot(np.r_[zn[0], zn], np.r_[no[0], nb], color=R, lw=1.6)
        ax.plot(zn, no, color=R, lw=0.8)
    a.set_ylim(0, 20)
    a.set_title("the tungsten in front of 1.2 m", loc="left", fontsize=10)
    a.text(55, 5.2, "k4geo default (grey)", color=G, fontsize=9.5)
    a.text(62, 14.8, "new, filled in (red)", color=R, fontsize=9.5)
    b.set_ylim(0, 4)
    b.set_title("the same, beam hole magnified", loc="left", fontsize=10)
    b_note = [b.text(0.8, 3.0, "k4geo: tip\nstarts at 6 cm,\nhole 5-10 mm", color=G, fontsize=9, va="center"),
              b.text(22, 1.35, "removed", color=R, fontsize=9, ha="center")]
    for x, lab, tx in ((15, "2 cm of tungsten", 1), (50, "8 cm of tungsten", 23)):
        r = K4.r_bore(x) if x < 20 else nzm._interp(t.points, x)
        a.annotate("", (x, K4.r_out(x)), (x, r), arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8, shrinkA=0, shrinkB=0))
        a.text(tx, K4.r_out(x) + 1.2, lab, fontsize=9, color="0.2")
    b.text(38, 2.35, "new: tip starts at 24 cm,\nfunnel open to 32 mm", color=R, fontsize=9)
    b.text(66, 0.62, "same hole from 62 cm on", color="0.2", fontsize=9)
    for ax in (a, b):
        ax.set_ylabel("r [cm]")
    m = np.load(P.OUT / "pool.npz")
    f_p = len(m["e"]) / min(P.N_POOL or 10 ** 9, len(m["e"])) / P.FACTOR
    e = np.arange(0, 121, 6.0)
    for n, col in zip(names, (G, R)):
        q = pd.concat(pd.read_csv(poly.OUT / "std" / n / g / "run" / "lineage_leaks.csv").assign(f=f_p if g[0] == "p" else 1.0) for g, _, _ in P.pieces())
        q = q[~LT.far(q, 10.0) & q.pdg.abs().isin((11, 22))]
        w, z = q.weight * q.f * q.ke_MeV / 2000, q.z_mm.abs() / 10
        c.stairs(np.histogram(z, e, weights=w)[0], e, color=col, lw=1.5)
        print(n, "MeV per decay out of 0-24, 24-62, 62-120, all:", [round(w[(z > u) & (z < v)].sum(), 2) for u, v in ((0, 24.2), (24.2, 62), (62, 120), (0, 600))])
    c.set_ylim(0)
    c.set_title("where photons and electrons come out into the detector [MeV per decay and 6 cm]", loc="left", fontsize=10)
    c.set_xlabel("distance from the collision point [cm]")
    c.set_xlim(0, 120)
    f.savefig(png, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    contacts(*sys.argv[2:]) if sys.argv[1] == "contacts" else draw(*sys.argv[1:])
