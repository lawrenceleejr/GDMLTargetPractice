"""One nozzle against another, electron by electron: python3 paired.py std A/B ... (POOL_N as in the runs; UNSEEN=1600)."""
import json
import os
import sys
import warnings

import numpy as np

import leak_totals as LT
import poly
import pool as P
import search

warnings.filterwarnings("ignore")
SEEN = int(os.environ.get("UNSEEN", 0))


def cut(x):
    return {**x, "p": {k: v[SEEN:] for k, v in x["p"].items()}, "r": {k: 0 * v for k, v in x["r"].items()}} if SEEN else x


rng, phys = np.random.default_rng(3), sys.argv[1]
for pair in sys.argv[2:]:
    a, b = pair.split("/")
    A, B = (cut(P.score(poly.OUT / phys / n)) for n in (a, b))
    l, e = search.loss(A, B)
    x, y = ({k: {"p": v["p"][SEEN:], "r": v["r"] * (not SEEN)} for k, v in LT.score((phys, n), poly.OUT).items()} for n in (a, b))
    o = []
    for k in ("neq", "energy", "photons"):
        u, v = x[k + ", into the detector"], y[k + ", into the detector"]
        w = {s: rng.poisson(1.0, (300, len(u[s]))) for s in "pr"}
        t = lambda q: w["p"] @ q["p"] + w["r"] @ q["r"]
        o.append(f"{k} {sum(u[s].sum() for s in 'pr') / sum(v[s].sum() for s in 'pr'):.2f}+-{(t(u) / t(v)).std():.2f}")
    J = {k: [float(v[1]), float(v[2])] for k, v in P.ratio(A, B).items() if k in search.GOAL} | {"mean": [float(np.exp(l)), float(np.exp(l) * e)]}
    J |= {k.split()[0]: [float(k.split()[1].split("+-")[0]), float(k.split("+-")[1])] for k in o}
    f = poly.RES / "paired.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[f"{phys} {pair} pool {P.N_POOL or 'all'}{' unseen' if SEEN else ''}"] = J
    f.write_text(json.dumps(d, indent=1))
    print(phys, pair, *(f"{k} {v[1]:.2f}+-{v[2]:.2f}" for k, v in P.ratio(A, B).items() if k in search.GOAL), f"mean {np.exp(l):.2f}+-{np.exp(l) * e:.2f} |", *o)
