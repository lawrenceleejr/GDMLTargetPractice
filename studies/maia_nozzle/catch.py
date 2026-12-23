"""Where can the halo be caught? Straight lines of the pool's hard electrons from
2 m, against the 5 sigma line and against the bores.  python3 catch.py"""
import json

import numpy as np

import nozzle as nzm
import pool as P
import waist
from hepmc_io import read_events

ps = [p for e in read_events(P.OUT / "pool.hepmc") for p in e["particles"]]
A = {k: np.array([p[k] for p in ps]) for k in ("x", "y", "z", "px", "py", "pz", "e")}
z = np.arange(-199.9, 200, 0.05)
X = (A["x"] / 10)[:, None] + (A["px"] / A["pz"])[:, None] * (z - (A["z"] / 10)[:, None])
Y = (A["y"] / 10)[:, None] + (A["py"] / A["pz"])[:, None] * (z - (A["z"] / 10)[:, None])
R = np.hypot(X, Y)
w = A["e"] / A["e"].sum()


def first(rb):
    out = R > rb
    return np.where(out.any(1), out.argmax(1), -1)


def show(name, rb):
    i = first(rb)
    zz = np.where(i < 0, 999, z[i])
    edges = [-200, -158, -140, -122, -100, -91, -66, -44, 0, 44, 200]
    s = "  ".join(f"{a}..{b}: {100 * w[(zz >= a) & (zz < b)].sum():.0f}%" for a, b in zip(edges, edges[1:]))
    # blunt: how far beyond the edge it strikes
    dep = np.array([R[k, j] - rb[j] for k, j in enumerate(i) if j >= 0]) * 10
    ww = w[i >= 0]
    print(f"{name:10s} {s}  never {100 * w[zz == 999].sum():.0f}%   <0.2 mm from the edge {100 * ww[dep < .2].sum() / ww.sum():.0f}% of what is struck")


sc = np.array([nzm.stay_clear(min(abs(v), 200)) for v in z])
print(len(ps), "electrons; median radius at 2 m [mm]", np.median(R[:, 0]) * 10, " at 1 m", np.median(R[:, np.argmin(abs(z + 100))]) * 10,
      " 5 sigma line at 2 / 1.5 / 1 m [mm]", *(round(10 * nzm.stay_clear(v), 2) for v in (200, 150, 100)))
show("limit", sc)
best = np.array(json.load(open("best/best.json"))["bore_cm"])
shapes = {n: np.array(waist.W[n], float) for n in ("k4geo", "thick90", "ring90_110_200", "b024")} | {"s017": best}
for n, p in shapes.items():
    show(n, np.interp(abs(z), p[:, 0], p[:, 1], left=2.3))
