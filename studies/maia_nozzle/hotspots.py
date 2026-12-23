"""Where the leak is made: the ancestry of every tracker and ECAL hit.

g4sim's /analysis/lineage keeps the whole step history of each particle that
enters the detector and of all its ancestors. Weighted with the hit it makes,
that history gives two maps of the tip, r against z:

  stream   hits per cm of vacuum or tungsten their ancestors flew through:
           bright vacuum is where new tungsten would stand in the way
  birth    where the photon that finally escapes was made or last scattered:
           bright tungsten is what radiates into the detector

Physics: std = FTFP_BERT, hp = FTFP_BERT_HP without the neutrons that are too
late to matter (T_LATE after the crossing), hpall = HP with all of them.

    python3 hotspots.py run std b024 [k4geo ...]     # four cores per shape
    python3 hotspots.py table                        # standard against HP

"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import collimate as col
import occupancy as occ
import staged

IMAGE = "gdmltp-nozzle:lineage"
OUT = col.r2.WORK / f"hotspots{col.TAG}"
T_IP = json.loads((col.r2.SRC / "source.json").read_text())["t_bunch_at_ip_ns"]
T_LATE = 50.0         # ns; the last prompt hits are 25 ns after the crossing (7.5 m)
NEUTRON_LIMIT = "/physics_engine/neutron/timeLimit {} ns"
PHYS = {"std": {},
        "hp": {"physics_list": "FTFP_BERT_HP", "pre_init": [NEUTRON_LIMIT.format(round(T_IP + T_LATE))]},
        "hpall": {"physics_list": "FTFP_BERT_HP"}}
LINEAGE = {"lineage": "lineage.csv", "lineage_pdg": [22, 11, -11], "lineage_max_ns": round(T_IP + T_LATE)}


def run(phys, names, jobs=4, lineage=True, bores=None):
    os.environ["GDMLTP_IMAGE_GEANT4"] = IMAGE
    staged.STAGEA = col.STAGE
    staged.split_tipzone(jobs)
    staged.EXTRA = {**PHYS[phys], **(LINEAGE if lineage else {})}
    for n in names:
        b = (bores or {}).get(n) or col.design(n)
        staged.evaluate_tip(b, OUT / phys / n, n_chunks=jobs, jobs=jobs)


def ratios(recs, keys=col.KEYS):
    """{name: record}, the first being the reference -> ratios with paired errors."""
    n = int(np.load(col.STAGE / "fixed.npz")["n_events"])
    tb = occ.bunch_times(col.r2.SRC / "source.hepmc")
    pe = {k: col.shadow.score(r, tb, n) for k, r in recs.items()}
    ref = pe[next(iter(pe))]
    boot = np.random.default_rng(3).integers(0, n, (400, n))
    return {k: {q: (float(p[q].sum()), float(p[q].sum() / ref[q].sum()),
                    float((p[q][boot].sum(1) / ref[q][boot].sum(1)).std())) for q in keys} for k, p in pe.items()}


def table():
    rec = lambda d: dict(np.load(d / "result.npz", allow_pickle=True))
    for name in sorted({d.parent.name for d in OUT.glob("*/*/result.npz")}):
        r = {p: rec(OUT / p / name) for p in PHYS if (OUT / p / name / "result.npz").exists()}
        print(name)
        for p, row in ratios(r).items():
            print(f"  {p:6s}" + "".join(f"{q}: {v[0]:9.1f} ({v[1]:.3f}+-{v[2]:.3f})  " for q, v in row.items()))


# ------------------------------------------------------------- the ancestry
def leaks(d):
    """All traced crossings with their hit weights (tracker, ECAL), events numbered globally."""
    out = []
    idx = [i for _, i in staged.split_tipzone(len(list(Path(d).glob("c*"))))]
    for k, ii in enumerate(idx):
        q = pd.read_csv(Path(d) / f"c{k}" / "run" / "lineage_leaks.csv")
        q["chunk"], q["source_event"] = k, ii[q.event.to_numpy()]
        out.append(q)
    q = pd.concat(out, ignore_index=True)
    rec = {f"cx_{a}": q[b].to_numpy() for a, b in dict(pdg="pdg", ke="ke_MeV", x="x_mm", y="y_mm", z="z_mm",
                                                       px="px", py="py", pz="pz", t="t_ns").items()}
    rec["cx_event"] = np.arange(len(q))          # one "event" per crossing: weights come back per crossing
    pe = occ.per_event(rec, np.full(len(q), T_IP), len(q))
    q["trk"], q["ecal"] = pe["trk_total"], pe["ecal_n"]
    return q[(q.trk > 0) | (q.ecal > 0)].reset_index(drop=True)


def steps(d):
    """The ancestors' polylines, one row per step, all chunks."""
    out = []
    for k in range(len(list(Path(d).glob("c*")))):
        s = pd.read_csv(Path(d) / f"c{k}" / "run" / "lineage.csv", dtype={"creator": "category", "process": "category"})
        s["chunk"] = k
        out.append(s)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    {"run": lambda: run(a[1], a[2:]), "table": table}[a[0]]()
