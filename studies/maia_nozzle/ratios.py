"""Small tables for the write-up: python3 ratios.py -> results/{hp_to_k4geo,hp_to_b024,pipe_to_s017}.json"""
import json
from pathlib import Path

import pool as P

RES = Path(__file__).resolve().parent / "results"


def save(name, d):
    (RES / name).write_text(json.dumps(d, indent=1))
    print(name, {n: {k: [round(x, 3) for x in v[:3]] for k, v in r.items() if k in ("trk_total", "ecal_n", "ecal_n_intime")}
                 for n, r in (d.items() if "trk_total" not in d else [("", d)])})


hp = {n: P.score(P.OUT / "hp" / n) for n in ("s017", "s022", "s011", "b024", "k4geo") if (P.OUT / "hp" / n).exists()}
for ref in ("k4geo", "b024"):
    save(f"hp_to_{ref}.json", {n: P.ratio(r, hp[ref]) for n, r in hp.items()})
save("pipe_to_s017.json", P.ratio(P.score(P.OUT / "std" / "s017_pipe", 0), P.score(P.OUT / "std" / "s017", 0)))
