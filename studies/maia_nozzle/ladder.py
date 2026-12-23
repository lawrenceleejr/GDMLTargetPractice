"""The milestones of the optimisation, scored alike: results/ladder.json, relative to k4geo.

    python3 ladder.py k4geo e030 b024 rings s017
"""
import json
import sys
from pathlib import Path

import pool as P

ref = P.score(P.OUT / "std" / "k4geo")
out = {n: P.ratio(P.score(P.OUT / "std" / n), ref) for n in sys.argv[1:]}
(Path(P.r2.HERE) / "results" / "ladder.json").write_text(json.dumps(out, indent=1))
for n, v in out.items():
    print(f"{n:8s}" + "  ".join(f"{k} {v[k][1]:.3f}+-{v[k][2]:.3f}" for k in ("trk_total", "ecal_n", "ecal_n_intime")))
