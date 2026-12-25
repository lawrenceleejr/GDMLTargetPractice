"""Where along the nozzle the photons, electrons and energy that reach the detector come out, from the weighted fast runs.

    POOL_N=800 python3 where_out.py std k4geo_r n10y_r n10uy_r
"""
import sys

import numpy as np
import pandas as pd

import leak_totals as LT
import poly
import pool as P

CUTS = [0, 35, 62, 110, 150, 200, 600]          # cm

if __name__ == "__main__":
    phys, *names = sys.argv[1:]
    m = np.load(P.OUT / "pool.npz")
    f_p = len(m["e"]) / min(P.N_POOL or 10 ** 9, len(m["e"])) / P.FACTOR
    print("per decay electron pool of 2000; |z| in cm:", CUTS)
    for n in names:
        q = pd.concat(pd.read_csv(poly.OUT / phys / n / t / "run" / "lineage_leaks.csv").assign(f=f_p if t[0] == "p" else 1.0) for t, _, _ in P.pieces())
        q = q[~LT.far(q, 10.0 if n == "k4geo_r" else poly.tip(n).t.angle)]
        w, z, p = q.weight * q.f / 2000, q.z_mm.abs() / 10, q.pdg.abs()
        for lab, v in (("photons", w * (p == 22)), ("EM energy [MeV]", w * q.ke_MeV * p.isin((11, 22))), ("e+-", w * (p == 11)), ("neutrons", w * (p == 2112))):
            h = np.histogram(z, CUTS, weights=v)[0]
            print(f"{n:10s} {lab:16s} total {h.sum():7.2f}   " + " ".join(f"{x:7.3f}" for x in h))
