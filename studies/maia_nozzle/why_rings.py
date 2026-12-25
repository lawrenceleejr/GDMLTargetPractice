"""Why rings in the hole beat a smooth hole, from the same electrons in the 8 degree nozzle with and without them.

    python3 why_rings.py rays                  # where the hard electrons hit the wall, and how deep under its surface
    python3 why_rings.py probe p8p_25_1_62_r p8u_25_1_62_r      # spray in the hole at a few depths: work/why/<name>
    python3 why_rings.py table                 # results/why_rings.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import poly
import pool as P
from hepmc_io import read_events

RES = Path(__file__).resolve().parent / "results" / "why_rings.json"
OUT = P.r2.WORK / "why"
PAIR = ("p8p_25_1_62_r", "p8u_25_1_62_r")


def rays(names=PAIR):
    """Straight flights of the pool's electrons from 2 m on: where they meet the wall."""
    E = np.array([[p[k] for k in ("x", "y", "z", "px", "py", "pz", "e")] for ev in read_events(P.OUT / "pool.hepmc") for p in ev["particles"]])
    x, y, z, px, py, pz, e = E.T
    grid = np.arange(-200, 0, 0.02)                                    # cm, the beam comes from the left
    out = {}
    for n in names:
        pts = poly.tip(n).t.points
        zz, rr = np.array([p for p in pts if p[0] <= 200]).T
        bore = np.interp(-grid, zz, rr)
        bore[-grid < zz[0]] = np.inf
        s = (grid[None] * 10 - z[:, None]) / pz[:, None]
        r = np.hypot(x[:, None] + s * px[:, None], y[:, None] + s * py[:, None]) / 10
        hit = r > bore[None]
        any_, k = hit.any(1), hit.argmax(1)
        ring = np.interp(-grid, *np.array([p for p in poly.tip(PAIR[1]).t.points if p[0] <= 200]).T)
        # how far below the smooth hole's surface the electron is where it enters the tungsten
        depth = 10 * (r[np.arange(len(k)), k] - ring[k])
        w = e / e.sum()
        out[n] = {"hit": float(w[any_].sum()), "z_cm": grid[k][any_].tolist(), "depth_mm": depth[any_].tolist(), "e_TeV": (e[any_] / 1e6).tolist()}
        d, ww = depth[any_], w[any_] / w[any_].sum()
        q = lambda f: float(np.interp(f, np.cumsum(ww[np.argsort(d)]), np.sort(d)))
        print(f"{n:16s} {any_.mean():.2f} of the electrons, {w[any_].sum():.2f} of the energy hits before the collision point; "
              f"depth at entry: median {q(.5):.2f} mm, 10-90% {q(.1):.2f}-{q(.9):.2f}; energy more than 0.5 mm deep {ww[d > .5].sum():.2f}, 1 mm {ww[d > 1].sum():.2f}, 2 mm {ww[d > 2].sum():.2f}")
        h, _ = np.histogram(grid[k][any_], [-200, -195, -172, -149.4, -139.3, -110.1, -100, -75, -61.6, -44, 0], weights=ww)
        print("   share by place", dict(zip(("pocket4", "ring3", "pocket3", "ring2", "pocket2", "ring1 narrowing", "ring1 widening", "pocket1", "neck", "front"), h.round(3))))
    return out


DISCS = (-199.9, -171.9, -149.35, -139.25, -110.05, -74.95, -61.63, -44.0, 0.0)      # cm: just behind (and before) each ring
FINE = tuple(sorted({*DISCS, *(-z - 0.05 for z in (190, 180, 164, 156, 144, 132, 125, 118, 105, 100, 95, 90, 85, 80, 70, 65, 56, 50, 35, 25, 12))}))


def probe(*names, n_pool=800, DISCS=FINE):
    """Weighted record of all that crosses thin discs across the smooth hole, in the same place in both nozzles."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    import boost
    import hotspots as hs
    import staged
    os.environ["GDMLTP_IMAGE_GEANT4"] = boost.IMAGE
    zz, rr = np.array([p for p in poly.tip(PAIR[1]).t.points if p[0] <= 200]).T
    todo = []
    for n in names:
        g = poly.tip(n).check().gdml()
        sol = vol = pla = ""
        for k, z in enumerate(DISCS):
            r = min(2.25, float(np.interp([-z - .05, -z + .05], zz, rr).min()) - 0.005)
            sol += f'    <tube name="Disc{k}_s" rmin="0" rmax="{r:.5f}" z="0.02" deltaphi="360" aunit="deg" lunit="cm"/>\n'
            vol += f'    <volume name="Disc{k}"><materialref ref="Vacuum"/><solidref ref="Disc{k}_s"/></volume>\n'
            pla += f'      <physvol name="Disc0x{k + 1}"><volumeref ref="Disc{k}"/><position name="Disc{k}_p" x="0" y="0" z="{z}" unit="cm"/></physvol>\n'
        g = g.replace("  </solids>", sol + "  </solids>").replace('    <volume name="World">', vol + '    <volume name="World">')
        g = g.replace("    </volume>\n  </structure>", pla + "    </volume>\n  </structure>")
        assert g.count("Disc0x") == len(DISCS)
        for k, (tag, f, ids) in enumerate(q for q in P.pieces(n_pool) if q[0][0] == "p"):
            c = OUT / "fine" / n / tag
            c.mkdir(parents=True, exist_ok=True)
            (c / "tip.gdml").write_text(g)
            if not (c / f.name).exists():
                os.link(f, c / f.name)
            cfg = staged._cfg("tip.gdml", f.name, len(ids), 7 + k, "Disc")
            cfg["geant4"].update({**boost.extra("std"), "exit_kill": False, "exit_min_ke": "10 MeV", "lineage_pdg": [22, 11, -11], "lineage_max_ns": round(hs.T_IP + 50)})
            todo.append((cfg, c))
    def one(t):
        staged._gdmltp(*t)
        for f in ("lineage.csv", "out.hepmc"):              # hundreds of MB each, not used
            (t[1] / "run" / f).unlink(missing_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, todo))


def table(names=PAIR, n_pool=800, DISCS=FINE):
    """Spray through the smooth hole's cross-section, going towards the collision point, primaries left out."""
    import pandas as pd
    L = {}
    for n in names:
        q = [pd.read_csv(OUT / "fine" / n / tag / "run" / "lineage_leaks.csv").assign(ev=lambda t, i=ids: np.asarray(i)[t.event]) for tag, _, ids in P.pieces(n_pool) if tag[0] == "p"]
        q = pd.concat(q)
        q = q[(q.track != 1) & (q.pz > 0)]
        q["disc"] = np.abs(q.z_mm.to_numpy()[:, None] / 10 - np.array(DISCS)).argmin(1)
        q["mrad"] = 1e3 * np.hypot(q.px, q.py) / q.pz
        L[n] = q
    b = np.random.default_rng(3).poisson(1.0, (300, n_pool)).astype("f4")
    out = {}
    for what, cut in (("energy above 10 MeV", 10.0), ("particles above 10 MeV", 10.0)):
        for k, z in enumerate(DISCS):
            v = {n: np.bincount(q.ev[m], (q.weight * (q.ke_MeV if what[0] == "e" else 1.0))[m], minlength=n_pool) for n, q in L.items() for m in [(q.disc == k) & (q.ke_MeV > (cut or 0))]}
            a, s = (v[n] for n in names)
            r = (b @ a) / (b @ s)
            out[f"{what} at {z}"] = [float(a.sum() / n_pool), float(s.sum() / n_pool), float(a.sum() / s.sum()), float(np.nanstd(r))]
            ang = [float(np.median(np.repeat(q.mrad[(q.disc == k) & (q.ke_MeV > 10)], 1))) for q in L.values()]
            print(f"{what:24s} z {z:7.1f} cm  rings {a.sum() / n_pool:10.4g}  smooth {s.sum() / n_pool:10.4g}  ratio {a.sum() / s.sum():.2f}+-{np.nanstd(r):.2f}  median mrad {ang[0]:.1f} {ang[1]:.1f}")
    RES.write_text(json.dumps(out, indent=1))


def figure(png=None):
    """The spray along the hole, rings against smooth; the rings as grey bands."""
    import standard_figs as sf
    d = json.loads(RES.read_text())
    k = "particles above 10 MeV"
    v = np.array([(-float(q.split(" at ")[1]), *d[q][:2]) for q in d if q.startswith(k + " at")])
    v = v[(v[:, 0] < 195) & (v[:, 0] >= 0)]
    v = v[np.argsort(-v[:, 0])]
    f, ax = sf.plt.subplots(figsize=(6.6, 3.0))
    rings = [(195, 172.1, "ring 3"), (149.3, 139.4, "ring 2"), (110, 75, "ring 1"), (61.6, 44.2, "neck")]
    for a, b, lab in rings:
        ax.axvspan(-a, -b, color="0.93", lw=0, zorder=0)
        ax.text(-(a + b) / 2, 1.01, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="0.45")
    ax.plot(-v[:, 0], v[:, 2], color="0.45", lw=1.2)
    ax.plot(-v[:, 0], v[:, 1], color="#C44E52", lw=1.4)
    ax.set_yscale("log")
    ax.set_yticks([30, 100, 300, 600], ["30", "100", "300", "600"])
    ax.minorticks_off()
    ax.set_ylim(25, 760)
    ax.set_xlim(-195, 0)
    ax.set_xticks([-200, -150, -100, -50, 0], ["2 m", "1.5 m", "1 m", "0.5 m", "collision\npoint"])
    ax.text(-124, 530, "smooth hole", color="0.35", ha="center", va="bottom", fontsize=9)
    ax.text(-120.5, 190, "with rings", color="#C44E52", ha="center", va="center", fontsize=9)
    ax.set_ylabel("spray in the hole, per electron")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(-195, 0)
    out = Path(__file__).resolve().parent / "figures" / "why_rings.pdf"
    f.savefig(out)
    if png:
        f.savefig(png, dpi=220)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "rays":
        rays()
    elif sys.argv[1] == "probe":
        probe(*sys.argv[2:])
    elif sys.argv[1] == "table":
        table()
    elif sys.argv[1] == "figure":
        figure(*sys.argv[2:])
