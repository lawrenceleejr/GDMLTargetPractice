"""Everything that leaves the nozzles, not only what makes a tracker or ECAL hit: neutrons, their
silicon damage (1 MeV equivalents) and the energy, relative to k4geo, from the fast simulation.

    python3 leak_totals.py std k4geo n10y n6y      # adds to results/leak_totals.json

neq: displacement damage in silicon relative to a 1 MeV neutron, read off the usual (ASTM E722 shaped)
curve at a few energies: good to some tens of percent, much better in a ratio of two similar spectra.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import pool as P

KE = [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, .05, .1, .2, .3, .5, .7, 1, 2, 3, 5, 8, 10, 14, 20, 50, 100, 200, 1e3, 1e4]
HARD = [.01, .001, .0002, .002, .02, .06, .12, .3, .5, .65, .75, 1, 1.05, 1.15, 1.5, 1.7, 1.8, 1.9, 1.9, 1.6, 1.2, .8, .6, .6]
F = Path(__file__).resolve().parent / "results" / "leak_totals.json"


def columns(q):
    p, e, w, z = q.pdg.abs().to_numpy(), q.ke_MeV.to_numpy(), q.weight.to_numpy(), q.z_mm.abs().to_numpy()
    n = (p == 2112) * w
    d = n * np.interp(np.log(np.maximum(e, 1e-9)), np.log(KE), HARD)
    return {"neutrons": n, "neq": d, "neq inside 60 cm": d * (z < 600), "neq 60-100 cm": d * ((z >= 600) & (z < 1000)),
            "neq 1-2 m": d * ((z >= 1000) & (z < 2000)), "neq beyond 2 m": d * (z >= 2000), "photons": (p == 22) * w,
            "energy": e * w, "photon energy": (p == 22) * e * w}


def score(a, base=P.OUT):
    phys, name = a
    m = np.load(P.OUT / "pool.npz")
    n = {"p": min(P.N_POOL or 10 ** 9, len(m["e"])), "r": int(m["n_rest"])}
    out = {}
    for tag, _, ids in P.pieces():
        q = pd.read_csv(base / phys / name / tag / "run" / "lineage_leaks.csv")
        f = 1.0 if tag[0] == "r" else len(m["e"]) / n["p"] / P.FACTOR
        for k, v in columns(q).items():
            out.setdefault(k, {s: np.zeros(n[s], "f4") for s in "pr"})[tag[0]] += np.bincount(ids[q.event.to_numpy()], v * f, minlength=n[tag[0]]).astype("f4")
    return out


if __name__ == "__main__":
    phys, names = sys.argv[1], list(dict.fromkeys(["k4geo", *sys.argv[2:]]))
    with ProcessPoolExecutor(2) as ex:
        S = dict(zip(names, ex.map(score, [(phys, n) for n in names])))
    rng = np.random.default_rng(3)
    ref = S["k4geo"]
    b = {s: rng.poisson(1.0, (300, len(ref["neq"][s]))).astype("f4") for s in "pr"}
    out = json.loads(F.read_text()) if F.exists() else {}
    tot = lambda x: float(x["p"].sum() + x["r"].sum())
    bt = lambda x: b["p"] @ x["p"] + b["r"] @ x["r"]
    for n in names:
        r = {k: [tot(v) / 2000, tot(v) / tot(ref[k]), float((bt(v) / bt(ref[k])).std())] for k, v in S[n].items()}
        out.setdefault(phys, {})[n] = r
        print(f"{n:8s}" + "  ".join(f"{k} {v[1]:.2f}+-{v[2]:.2f}" if n != "k4geo" else f"{k} {v[0]:.3g}" for k, v in r.items()))
    F.write_text(json.dumps(out, indent=1))
