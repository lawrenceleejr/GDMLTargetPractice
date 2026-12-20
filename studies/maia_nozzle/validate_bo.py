"""Validate the Bayesian-optimisation result on FRESH decays.

The optimisation saw every event of work/source (stage A + B, staged). This
generates an independent final-focus source (other seed) and runs the FULL,
unstaged simulation of k4geo, the surrogate's robust optimum and the best
evaluated shape on it, so the quoted gain carries no selection bias and no
staging approximation.

    python3 validate_bo.py source  --ff-decays 1700      # new stage-1 source
    python3 validate_bo.py run
    python3 validate_bo.py table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bo  # noqa: E402
import evaluate as ev  # noqa: E402
import shape  # noqa: E402

WORK = HERE / "work"
SRC2 = WORK / "source2"
RUNS = WORK / "runs_fresh"


def candidates():
    rep = json.loads((bo.BO / "report.json").read_text())
    best = rep["best_by_surrogate"][0]
    return {
        "k4geo": shape.TipNozzle(shape.Tip(), "k4geo"),
        "bo_robust": shape.TipNozzle(shape.Tip(**rep["robust_minimum"]["tip"]),
                                     "BO robust optimum"),
        "bo_best": shape.TipNozzle(shape.Tip(**best["tip"]),
                                   f"BO best evaluated ({best['tag']})"),
    }


def run(seed=7):
    chunks, e_in, origin = ev.split_source(SRC2 / "source.hepmc", 4, WORK / "chunks_s2")
    for name, nz in candidates().items():
        d = RUNS / name
        print(f"{name}: {nz.label} {nz.tip.to_dict()}", flush=True)
        ev.evaluate(nz.validate(), chunks, d, seed=seed)


def table():
    meta = json.loads((SRC2 / "source.json").read_text())
    chunks, e_in, origin = ev.split_source(SRC2 / "source.hepmc", 4, WORK / "chunks_s2")
    n = len(e_in)
    n_dec = n * meta["n_decays"] / meta["n_events"]
    res = {k: dict(np.load(RUNS / k / "result.npz", allow_pickle=True))
           for k in candidates() if (RUNS / k / "result.npz").exists()}
    ref = res["k4geo"]
    rows = {}
    for k, r in res.items():
        s = ev.summary(r, n, n_dec)
        row = {"label": candidates()[k].label, "tip": candidates()[k].tip.to_dict(),
               "per_decay": {q: (s[q], s[q + "_err"]) for q in ("E", "N_gamma", "N_neutron")}}
        for q in ("E", "N_gamma", "N_neutron"):
            row[q] = ev.paired_ratio(ref, r, n, q)
        g, nn = row["N_gamma"][0], row["N_neutron"][0]
        row["loss"] = float(np.log(0.5 * (g + nn)))
        rows[k] = row
        print(f"{k:10s} photons {g:.2f}+-{row['N_gamma'][1]:.2f}  neutrons {nn:.2f}+-"
              f"{row['N_neutron'][1]:.2f}  energy {row['E'][0]:.2f}+-{row['E'][1]:.2f}  "
              f"L={row['loss']:+.3f}")
    (WORK / "table_fresh.json").write_text(json.dumps(rows, indent=1))
    print(f"{n} fresh events = {n_dec:.0f} decays")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["source", "run", "table"])
    ap.add_argument("--ff-decays", type=int, default=1700)
    a = ap.parse_args()
    if a.cmd == "source":
        import ff_source
        ff_source.main(["--ff-decays", str(a.ff_decays), "--seed", "777", "-o", str(SRC2)])
    elif a.cmd == "run":
        run()
    else:
        table()
