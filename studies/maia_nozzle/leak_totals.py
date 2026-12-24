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


def far(q, angle):
    """Does the straight line of flight meet the opposite nozzle? Such a particle never crosses the detector
    proper; it leaves the near nozzle's bore or face and showers in the far one."""
    import nozzle as nzm
    k4 = nzm.Nozzle()
    zz = np.r_[np.linspace(6 if angle == 10 else 2.3 / np.tan(np.radians(angle)), 100, 60), np.linspace(105, 595, 50)]
    R = 10 * np.array([k4.r_out(z) if angle == 10 else min(np.tan(np.radians(angle)) * z, k4.r_out(z)) for z in zz])
    x, y, z, px, py, pz = (q[c].to_numpy()[:, None] for c in ("x_mm", "y_mm", "z_mm", "px", "py", "pz"))
    side = -np.sign(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (side * 10 * zz - z) / pz
        r = np.hypot(x + s * px, y + s * py)
    return ((s > 0) & (r < R)).any(1)


def columns(q, angle=10.0):
    p, e, w, z = q.pdg.abs().to_numpy(), q.ke_MeV.to_numpy(), q.weight.to_numpy(), q.z_mm.abs().to_numpy()
    n = (p == 2112) * w
    d = n * np.interp(np.log(np.maximum(e, 1e-9)), np.log(KE), HARD)
    return {"neutrons": n, "neq": d, "neq inside 60 cm": d * (z < 600), "neq 60-100 cm": d * ((z >= 600) & (z < 1000)),
            "neq 1-2 m": d * ((z >= 1000) & (z < 2000)), "neq beyond 2 m": d * (z >= 2000), "photons": (p == 22) * w,
            "energy": e * w, "photon energy": (p == 22) * e * w, **{k + ", into the detector": v * ~far(q, angle) for k, v in
            (("neutrons", n), ("neq", d), ("photons", (p == 22) * w), ("energy", e * w))}}


def score(a, base=P.OUT):
    phys, name = a
    m = np.load(P.OUT / "pool.npz")
    n = {"p": min(P.N_POOL or 10 ** 9, len(m["e"])), "r": int(m["n_rest"])}
    out, angle = {}, json.loads((base / phys / name / "shape.json").read_text()).get("angle", 10.0)
    for tag, _, ids in P.pieces():
        q = pd.read_csv(base / phys / name / tag / "run" / "lineage_leaks.csv")
        f = 1.0 if tag[0] == "r" else len(m["e"]) / n["p"] / P.FACTOR
        for k, v in columns(q, angle).items():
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
