"""Where the ECAL hits in time with a collision come from, shape by shape.

    python3 intime.py b024 s005 ...          # shapes of the pool runs
"""
import sys
import warnings

import numpy as np
import pandas as pd

import hotspots as hs
import occupancy as occ
import pool as P

warnings.filterwarnings("ignore")
for n in sys.argv[1:]:
    q = hs.leaks(P.OUT / "std" / n)
    rec = {f"cx_{a}": q[b].to_numpy() for a, b in P.boost.FIELDS.items()}
    q["now"] = occ.hits(rec, hs.T_IP)["ecal_n_intime"] * q.weight
    key = {(r.chunk, r.event, r.track, r.x_mm): r.now for r in q.itertuples()}
    R = []
    for r, Q, pdg, gen, _ in hs.histories(P.OUT / "std" / n):
        w = key[(r.chunk, r.event, r.track, r.x_mm)]
        if w:
            u = np.array([r.px, r.py, r.pz])
            R.append((w, *Q[gen[-1], 2:3], np.hypot(*Q[gen[-1], :2]), r.z_mm / 10, np.hypot(r.x_mm, r.y_mm) / 10,
                      r.ke_MeV, 1e3 * np.arccos(r.pz / np.linalg.norm(u)), r.source_event))
    h = pd.DataFrame(R, columns="w born r_born exit r_exit ke mrad ev".split())
    print(f"{n}: {h.w.sum():.0f} in time from {h.ev.nunique()} decays")
    for c, B in (("born", [-200, -105, -80, -66, -41, -24, -12, 12, 24, 41, 66, 200]), ("r_born", [0, .5, 1, 2, 2.5, 3.5, 5, 8, 20]),
                 ("exit", [-600, -60, -41, -24, -12, 0, 12, 24, 41, 66, 600]), ("ke", [.5, 1, 2, 5, 20, 1e5]), ("mrad", [0, 100, 200, 400, 800, 3200])):
        g = h.groupby(pd.cut(h[c], B), observed=True).w.sum()
        print(f"   {c:7s}" + "  ".join(f"{k.left:g}..{k.right:g}: {v:.0f}" for k, v in g.items() if v >= 3))
