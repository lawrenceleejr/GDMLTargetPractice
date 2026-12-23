"""Small tables for the write-up: python3 ratios.py -> results/{hp_to_k4geo,hp_to_b024,pipe_to_s017,s022_to_s017}.json"""
import json
from pathlib import Path

import numpy as np

import pool as P
import winner as W

RES = Path(__file__).resolve().parent / "results"


def save(name, d):
    (RES / name).write_text(json.dumps(d, indent=1))
    print(name, {n: {k: [round(x, 3) for x in v[:3]] for k, v in r.items() if k in ("trk_total", "ecal_n", "ecal_n_intime")}
                 for n, r in (d.items() if "trk_total" not in d else [("", d)])})


hp = {n: P.score(P.OUT / "hp" / n) for n in ("s017", "s022", "s011", "b024", "k4geo") if (P.OUT / "hp" / n).exists()}
for ref in ("k4geo", "b024"):
    save(f"hp_to_{ref}.json", {n: P.ratio(r, hp[ref]) for n, r in hp.items()})
save("pipe_to_s017.json", P.ratio(P.score(P.OUT / "std" / "s017_pipe", 0), P.score(P.OUT / "std" / "s017", 0)))


def full(a, ref):
    """a against ref, both in the full simulation on the same decays."""
    n = sum(c[2] for c in W.L.chunks()[0])
    t = W.occ.bunch_times(W.L.SRC / "source.hepmc", n)
    pe = {}
    for k in (a, ref):
        r = dict(np.load(W.RUNS / k / "result.npz", allow_pickle=True))
        e, pdg, ke = r["cx_event"].astype(int), r["cx_pdg"].astype(int), r["cx_ke"]
        c = lambda m, w=None: np.bincount(e[m], None if w is None else w[m], minlength=n)
        pe[k] = {**W.at_detector(r, t, n), "photons": c(pdg == 22), "neutrons": c(pdg == 2112),
                 "photons_20MeV": c((pdg == 22) & (ke > 20)), "energy": c(pdg != 0, ke)}
    b = np.random.default_rng(3).poisson(1.0, (400, n)).astype(np.float32)
    return {q: [float(v.sum() / n), float(v.sum() / pe[ref][q].sum()), float(((b @ v) / (b @ pe[ref][q])).std())]
            for q, v in pe[a].items()}


# the search's lowest ECAL count against the recommended shape
pair = {"std": P.ratio(P.score(P.OUT / "std" / "s022", 0), P.score(P.OUT / "std" / "s017", 0)),
        "hp": P.ratio(hp["s022"], hp["s017"]), "full": full("s022_pipe", "s017_pipe")}
save("s022_to_s017.json", pair)
print({k: [round(x, 3) for x in v] for k, v in pair["full"].items()})
