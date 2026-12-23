"""Regular fins along the bore, against the irregular rings the search chose.

Every shape keeps s017's front (tip, cavity, lip) and touches the same envelope,
the line through s017's own tight sections; only where the 1.65 cm pockets are
cut between them differs. fin<t>_<p>: fins t cm long every p cm from the neck to 2 m.
s017_fins: s017 with a 3 cm fin in each pocket (two in the last);
s017_finsback: the same fins 1 mm behind the envelope, so the halo cannot graze them.

    python3 fins.py run          # work/pool/std/<name>, rest sample showered five times
    python3 fins.py table        # results/fins.json
"""
import json
import sys
from pathlib import Path

import numpy as np

import pool as P
import waist

S17 = [tuple(p) for p in json.loads((P.OUT / "std" / "s017" / "shape.json").read_text())["points"]]
TIGHT = [p for p in S17 if p[1] < 0.7] + [(200.0, waist.sc(200.0))]
FRONT = S17[:3]
Z0, Z1 = TIGHT[0][0], 200.0


def env(z, dr=0.0):
    """s017's envelope, never inside the beam's 5 sigma."""
    return max(float(np.interp(z, *zip(*TIGHT))), waist.sc(z)) + dr


def fin(z0, z1, dr=0.0):
    zs = [z0] + [z for z, _ in TIGHT if z0 < z < z1] + [z1]
    return [(z, env(z, dr)) for z in zs]


def shape(blocks):
    pts = list(FRONT)
    for b in sorted(blocks):
        if b[0][0] - 0.1 > pts[-1][0] + 1e-6:
            if len(pts) > len(FRONT):
                pts.append((b[0][0] - 0.1, 1.65))
        pts += b
        if b[-1][0] < Z1 - 0.2:
            pts.append((b[-1][0] + 0.1, 1.65))
    if pts[-1][0] < Z1:
        pts.append((Z1, 1.65))
    return [(round(float(z), 3), float(r)) for z, r in pts]


def regular(t, p):
    return shape([fin(z, min(z + t, Z1)) for z in np.arange(Z0, Z1 - 1, p)])


OWN = [fin(44.33, 66.085), fin(91.464, 121.594), fin(140.0, 157.784)]
EXTRA = (77.0, 129.5, 170.0, 184.0)
SHAPES = {"fin3_10": regular(3, 10), "fin5_20": regular(5, 20), "fin10_20": regular(10, 20), "fin10_40": regular(10, 40),
          "s017_fins": shape(OWN + [fin(z, z + 3) for z in EXTRA]),
          "s017_finsback": shape(OWN + [fin(z, z + 3, 0.1) for z in EXTRA])}


def run(names):
    for n in names or SHAPES:
        P.run("std", {n: waist.Tip(SHAPES[n], label=n)})
        P.rests(n, n=4)
        print(n, "rests done", flush=True)


def table():
    ref = P.score(P.OUT / "std" / "s017")
    out = {}
    for n in ("s017", "b024", *SHAPES):
        if (P.OUT / "std" / n / "shape.json").exists():
            out[n] = {"to_s017": P.ratio(P.score(P.OUT / "std" / n), ref), "points": SHAPES.get(n)}
            print(f"{n:14s}" + "  ".join(f"{k} {out[n]['to_s017'][k][1]:.2f}+-{out[n]['to_s017'][k][2]:.2f}" for k in ("trk_total", "ecal_n", "ecal_n_intime")))
    (Path(P.r2.HERE) / "results" / "fins.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else table()
