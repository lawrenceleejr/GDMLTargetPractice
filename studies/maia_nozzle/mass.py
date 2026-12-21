"""Mass study: the optimised tip (e030) on slimmer layered sections.

The outer cone beyond 1 m (17.6 cm at 1 m -> 55 cm at 5.95 m in k4geo) is far
inside the 10-degree acceptance, so its size is a shielding choice. Each
variant keeps the k4geo layering under a smaller outer radius at 5.95 m:
the same BCH2 liner thickness profile and the same 4 cm W cladding, the core
shrinking accordingly. Full (unstaged) simulation on the fresh source, paired
with the e030 validation run (runs_fresh/bo_best, same events and seed).

    python3 mass.py run
    python3 mass.py table
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import nozzle as nzm  # noqa: E402
import shape  # noqa: E402

WORK = HERE / "work"
R_ENDS = (45.0, 35.0, 25.0)


def e030():
    evals = json.loads((HERE / "results" / "bo_evals.json").read_text())
    return shape.Tip(**next(e for e in evals if e["tag"] == "e030")["tip"])


def variants():
    t = e030()
    out = {"r55": shape.TipNozzle(t, "e030, back r = 55 cm (k4geo)")}
    for R in R_ENDS:
        out[f"r{R:.0f}"] = shape.TipNozzle(t, f"e030, back r = {R:.0f} cm", back=nzm.Nozzle(r_end=R))
    return out


def run():
    chunks, _, _ = ev.split_source(WORK / "source2" / "source.hepmc", 4, WORK / "chunks_s2")
    for name, nz in variants().items():
        if name == "r55":
            continue
        ev.evaluate(nz.validate(), chunks, WORK / "runs_mass" / name)


def table():
    meta = json.loads((WORK / "source2" / "source.json").read_text())
    chunks, e_in, _ = ev.split_source(WORK / "source2" / "source.hepmc", 4, WORK / "chunks_s2")
    n = len(e_in)
    n_dec = n * meta["n_decays"] / meta["n_events"]
    k4 = dict(np.load(WORK / "runs_fresh" / "k4geo" / "result.npz", allow_pickle=True))
    paths = {"r55": WORK / "runs_fresh" / "bo_best"}
    paths.update({k: WORK / "runs_mass" / k for k in variants() if k != "r55"})
    rows = {}
    for name, nz in variants().items():
        p = paths[name] / "result.npz"
        if not p.exists():
            continue
        r = dict(np.load(p, allow_pickle=True))
        s = ev.summary(r, n, n_dec)
        row = {"label": nz.label, "W_litres": nz.tungsten_volume_l(),
               "W_tonnes": nz.tungsten_volume_l() * 18.0 / 1000.0, "per_decay": s}
        for q in ("N", "N_gamma", "N_neutron", "N_e", "E"):
            row[q] = ev.paired_ratio(k4, r, n, q)
        row["regions"] = ev.regions(r, n_dec)
        rows[name] = row
        print(f"{name}: {row['W_tonnes']:5.1f} t  all {row['N'][0]:.2f}+-{row['N'][1]:.2f}  "
              f"photons {row['N_gamma'][0]:.2f}+-{row['N_gamma'][1]:.2f}  neutrons "
              f"{row['N_neutron'][0]:.2f}+-{row['N_neutron'][1]:.2f}  energy {row['E'][0]:.2f}+-{row['E'][1]:.2f}")
    (WORK / "table_mass.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else table()
