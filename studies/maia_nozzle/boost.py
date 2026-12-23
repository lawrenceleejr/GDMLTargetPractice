"""Fast weighted runs: thinned showers (/analysis/roulette).

Beyond the waist and deep inside the tungsten a shower branch of energy E < E0
is kept only often enough to carry the weight min(E0/E, 1/KEEP). The mean
number of hits is unchanged, and the time goes into more decays or shapes
instead of soft branches that never make a hit. The scores come from the
weighted ancestry record, never from result.npz (unweighted).

    python3 boost.py check std b024          # against the unweighted run, at 1 m
    python3 boost.py check std k4geo         # the same at 2 m
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import collimate as col
import hotspots as hs
import occupancy as occ
import staged

r2 = col.r2
IMAGE = "gdmltp-nozzle:boost"
BELOW, KEEP = 1000.0, 0.01
NEAR = 300.0, 0.1                # the same, milder, near the surfaces inside the waist
BEYOND, DEEPER = 105.0, 1.5      # cm: where it is played (see RouletteStacking.hh)
OUT = r2.WORK / "boost"
KEYS = ("trk_total", "ecal_n", "ecal_E", "ecal_n_intime")
FIELDS = dict(pdg="pdg", ke="ke_MeV", x="x_mm", y="y_mm", z="z_mm", px="px", py="py", pz="pz", t="t_ns")


def extra(phys, below=BELOW, keep=KEEP):
    x = {**hs.PHYS[phys], **hs.LINEAGE}
    return {**x, "roulette": {"below_MeV": below, "keep": keep,
                                 "beyond_z_cm": BEYOND, "deeper_cm": DEEPER,
                                 "near_below_MeV": NEAR[0], "near_keep": NEAR[1]}} if keep < 1 else x


def run(phys, tips, out=None, jobs=4, stage="2m", below=BELOW, keep=KEEP, seed=7):
    """tips: {name: shape}. stage: '2m' (round 3's cut) or '1m' (collimate.py's)."""
    os.environ["GDMLTP_IMAGE_GEANT4"] = IMAGE
    staged.EXTRA = extra(phys, below, keep)
    for n, t in tips.items():
        t0, d = time.time(), (out or OUT / stage / phys) / n
        if stage == "2m":
            r2.evaluate_tip(t, d, n_chunks=jobs, jobs=jobs, seed=seed)
        else:
            staged.STAGEA = col.STAGE
            staged.evaluate_tip(t, d, n_chunks=jobs, jobs=jobs, seed=seed)
        print(f"{n} done in {time.time() - t0:.0f} s", flush=True)


def score(d, stage="2m"):
    """Weighted scores per source event: the leaks file plus stage A's direct part."""
    A = r2.STAGEA if stage == "2m" else col.STAGE
    fx = dict(np.load(A / "fixed.npz"))
    n = int(fx["n_events"])
    staged.STAGEA = A
    d = Path(d)
    pe = col.shadow.score(fx, np.full(n, hs.T_IP), n)
    pe = {k: pe[k].astype(float) for k in KEYS}
    for k, (_, idx) in enumerate(staged.split_tipzone(len(list(d.glob("c*"))))):
        q = pd.read_csv(d / f"c{k}" / "run" / "lineage_leaks.csv")
        if not len(q):
            continue
        rec = {f"cx_{a}": q[b].to_numpy() for a, b in FIELDS.items()}
        rec["cx_event"] = np.arange(len(q))
        one = col.shadow.score(rec, np.full(len(q), hs.T_IP), len(q))
        w = q.weight.to_numpy() if "weight" in q else np.ones(len(q))
        for key in KEYS:
            pe[key] += np.bincount(idx[q.event.to_numpy()], weights=one[key] * w, minlength=n)
    return pe


def ratio(a, ref, n_boot=400):
    """{key: (sum, a/ref, paired bootstrap error)} over the source events."""
    n = len(ref["ecal_n"])
    b = np.random.default_rng(3).integers(0, n, (n_boot, n))
    return {k: (float(a[k].sum()), float(a[k].sum() / ref[k].sum()),
                float((a[k][b].sum(1) / ref[k][b].sum(1)).std())) for k in KEYS}


def show(name, r):
    print(f"{name:22s}" + "  ".join(f"{k.replace('_total', '').replace('_n', '')} {v[0]:8.1f} "
                                    f"({v[1]:.3f}+-{v[2]:.3f})" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "check":
        phys, name = a[1:3]
        stage = "1m" if name != "k4geo" else "2m"
        if stage == "1m":
            ref = score(hs.OUT / phys / name, "1m")
        else:                     # round 3's unweighted reference, cut at 2 m
            q = dict(np.load(r2.R2 / "ref_k4geo" / "result.npz", allow_pickle=True))
            m = int(np.load(r2.STAGEA / "fixed.npz")["n_events"])
            ref = {k: v for k, v in col.shadow.score(q, np.full(m, hs.T_IP), m).items() if k in KEYS}
        show("unweighted", ratio(ref, ref))
        below, keep = float(a[3]) if len(a) > 3 else BELOW, float(a[4]) if len(a) > 4 else KEEP
        out = OUT / f"check_{below:g}_{keep:g}" / phys
        if stage == "2m":
            import waist
        run(phys, {name: waist.tip(name) if stage == "2m" else hs.design(name)}, out, stage=stage, below=below, keep=keep)
        show(f"below {below:g} MeV, {keep:g}", ratio(score(out / name, stage), ref))
