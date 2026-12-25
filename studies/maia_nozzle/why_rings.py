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
            r = 2.28 if z == 0 else float(np.interp([-z - .05, -z + .05], zz, rr).min()) - 0.005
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
            cfg["geant4"].update({**boost.extra("std"), "exit_kill": False, "exit_min_ke": "0.1 MeV", "lineage_pdg": [22, 11, -11], "lineage_max_ns": round(hs.T_IP + 50)})
            todo.append((cfg, c))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda t: staged._gdmltp(*t), todo))
    for _, c in todo:
        for x in [*(c / "run").glob("*.root"), c / "run" / "lineage.csv"]:
            x.unlink(missing_ok=True)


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
    for what, cut in (("energy", None), ("particles above 10 MeV", 10.0), ("particles above 0.5 MeV", 0.5)):
        for k, z in enumerate(DISCS):
            v = {n: np.bincount(q.ev[m], (q.weight * (q.ke_MeV if cut is None else 1.0))[m], minlength=n_pool) for n, q in L.items() for m in [(q.disc == k) & (q.ke_MeV > (cut or 0))]}
            a, s = (v[n] for n in names)
            r = (b @ a) / (b @ s)
            out[f"{what} at {z}"] = [float(a.sum() / n_pool), float(s.sum() / n_pool), float(a.sum() / s.sum()), float(np.nanstd(r))]
            ang = [float(np.median(np.repeat(q.mrad[(q.disc == k) & (q.ke_MeV > 10)], 1))) for q in L.values()]
            print(f"{what:24s} z {z:7.1f} cm  rings {a.sum() / n_pool:10.4g}  smooth {s.sum() / n_pool:10.4g}  ratio {a.sum() / s.sum():.2f}+-{np.nanstd(r):.2f}  median mrad {ang[0]:.1f} {ang[1]:.1f}")
    RES.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "rays":
        rays()
    elif sys.argv[1] == "probe":
        probe(*sys.argv[2:])
    elif sys.argv[1] == "table":
        table()
