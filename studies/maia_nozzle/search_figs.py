"""Figures of the twelve-parameter search (Tufte style, one panel per PDF).

    python3 search_figs.py section s017      # bore of a shape against k4geo and b024
    python3 search_figs.py tried s017 s011   # tracker against ECAL hits, every shape run
    python3 search_figs.py born b024 s017    # where the particles that make the ECAL hits are born
"""
import json
import sys

import numpy as np

import nozzle as nzm
import pool as P
import search as S
import shape
import standard_figs as sf
import waist

plt = sf.plt
INK, RED, STEEL, GREY = "#22303c", "#b5482f", "#b9c4d0", "0.45"


def bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def section(name):
    pts = json.loads((P.OUT / "std" / name / "shape.json").read_text())["points"]
    k4 = nzm.Nozzle()
    z = np.linspace(pts[0][0], 200, 6000)
    inner = np.interp(z, *zip(*pts))
    outer = np.minimum([min(shape.r_out(a), k4.r_out(a)) for a in z], 5.0)
    f, ax = plt.subplots(figsize=(6.8, 2.8))
    ax.fill_between(z, inner, outer, color=STEEL, lw=0)
    ax.plot(z, inner, color=INK, lw=0.9)
    zz = np.linspace(6, 200, 4000)
    ax.plot(zz, np.interp(zz, *zip(*waist.tip("k4geo").points)), color=RED, lw=0.8, ls=(0, (4, 2)))
    ax.plot(zz, [nzm.stay_clear(a) for a in zz], color="0.35", lw=0.6, ls=":")
    ax.text(150, 3.6, "tungsten", color=INK, fontsize=8, ha="center")
    ax.text(200, 0.86, "k4geo bore", color=RED, fontsize=8, ha="right")
    ax.text(3, 0.08, "kept clear for the beam", color="0.35", fontsize=8)
    ax.set(xlim=(0, 200), ylim=(0, 5), xlabel="distance from the collision point [cm]", ylabel="radius [cm]")
    bare(ax)
    sf.save_pdf(f, sf.OUT / f"search_section_{name}")
    plt.close(f)


def tried(*names):
    d = json.loads(S.LOG.read_text())
    k = P.ratio(P.score(P.OUT / "std" / "k4geo"), P.score(P.OUT / "std" / "b024"))
    kt, ke = k["trk_total"][1], k["ecal_n"][1]
    f, ax = plt.subplots(figsize=(4.8, 3.5))
    for n, e in d.items():
        x, y = 100 * e["to_b024"]["trk_total"][1] / kt, 100 * e["to_b024"]["ecal_n"][1] / ke
        hand = n[0] != "s"
        if n in (*names, "b024"):
            c = INK if n != "b024" else RED
            sx, sy = (0, 0) if n == "b024" else (100 * e["to_b024"]["trk_total"][2] / kt, 100 * e["to_b024"]["ecal_n"][2] / ke)
            ax.errorbar(x, y, xerr=sx, yerr=sy, fmt="o", ms=4.5, color=c, lw=0.7)
            left = n == names[-1] and len(names) > 1
            ax.annotate(n, (x, y), (-6, -11) if left else (6, 5), textcoords="offset points", fontsize=8, color=c,
                        ha="right" if left else "left")
        else:
            ax.plot(x, y, "o", ms=3.2, mfc="w" if hand else GREY, mec=GREY, mew=0.7)
    ax.set(xscale="log", yscale="log", xlabel="tracker hits, % of k4geo", ylabel="ECAL hits, % of k4geo")
    for a, t in ((ax.xaxis, (5, 10, 20, 50, 100, 200)), (ax.yaxis, (1, 2, 5, 10, 20, 50))):
        a.set_major_locator(plt.FixedLocator(t))
        a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_locator(plt.NullLocator())
    bare(ax)
    sf.save_pdf(f, sf.OUT / "search_tried")
    plt.close(f)


def born(*names):
    """ECAL hits per 2000 decays and cm, by where the particle that makes them was
    born: the upstream nozzle on the left, the downstream one on the right."""
    import hotspots as hs
    import occupancy as occ
    B = np.arange(-120, 121, 4.0)
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    top = {}
    for n, c in zip(names, (RED, INK)):
        d = P.OUT / "std" / n
        q = hs.leaks(d)
        rec = {f"cx_{a}": q[b].to_numpy() for a, b in P.boost.FIELDS.items()}
        q["hit"] = occ.hits(rec, hs.T_IP)["ecal_n"] * q.weight
        key = {(r.chunk, r.event, r.track, r.x_mm): r.hit for r in q.itertuples()}
        z, w = [], []
        for r, Q, pdg, gen, _ in hs.histories(d):
            h = key[(r.chunk, r.event, r.track, r.x_mm)]
            if h:
                z.append(Q[gen[-1], 2]); w.append(h)
        t = P.ratio(P.score(d, 0), P.score(d, 0))["ecal_n"][0]
        h = np.histogram(z, B, weights=np.array(w) * t / np.sum(w))[0] / np.diff(B)
        ax.stairs(h, B, color=c, lw=1.0)
        top[n] = (h, t)
        print(n, f"{t:.0f} hits per 2000 decays; born on the downstream side {h[B[:-1] >= 0].sum() * 4:.0f}")
    for n, c in zip(names, (RED, INK)):
        h, t = top[n]
        i = int(np.argmax(np.where(B[:-1] > 0, h, 0))) if n == names[0] else int(np.argmax(np.where(B[:-1] < 0, h, 0)))
        ax.annotate(f"{n}: {t:.0f} hits per 2000 decays", (B[i + 1], h[i]), (6, -2) if n == names[0] else (-20, 26),
                    textcoords="offset points", fontsize=8, color=c, va="top" if n == names[0] else "bottom",
                    ha="left" if n == names[0] else "right")
    ax.set(xlim=(-120, 120), ylim=(0, None), ylabel="ECAL hits per cm",
           xlabel="where the particle was born, z [cm]    (beam from the left, collision point at 0)")
    ax.set_xticks([-120, -80, -40, 0, 40, 80, 120])
    bare(ax)
    sf.save_pdf(f, sf.OUT / "search_born")
    plt.close(f)


if __name__ == "__main__":
    {"section": section, "tried": tried, "born": born}[sys.argv[1]](*sys.argv[2:])
