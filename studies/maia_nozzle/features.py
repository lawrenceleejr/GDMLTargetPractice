"""One change at a time to the necked tip b024, each aimed at a hot spot.

hotspots.py shows where b024's hits come from (standard physics):
  rim    41% of tracker and 23% of ECAL hits start on the first 1.5 mm of the
         upstream neck's back rim (z = -66 cm), in the direct stream; the splash
         crosses the front and lands on the thin lip of the other nozzle
  slope  20% / 30% start on the open front (25-41 cm) of the far nozzle
  face    8% / 17% on its neck's flat face, behind 4-5 cm of wall

Take-away tests say which parts of b024 matter; the others add a feature.

    python3 features.py list
    python3 features.py run hp ring80 ...    # work/hotspots/<physics>/<name>
    python3 features.py table hp             # results/features_<physics>.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import collimate as col
import hotspots as hs

E = 0.1                                      # length of a step face [cm]
FRONT = [(12.0, 2.05), (15.0, 1.97), (40.9, 1.35)]
NECK = [(41.0, 0.66), (66.0, 0.41)]
RP = 1.65


def bore(front, blocks, rp=RP):
    """Open front, then tungsten blocks [(z0, r0), (z1, r1), ...] with pockets
    of radius rp between them and behind the last, up to the waist."""
    p = list(front)
    for i, b in enumerate(blocks):
        if i:
            p += [(p[-1][0] + E, rp), (b[0][0] - E, rp)]
        p += list(b)
    if p[-1][0] < 100:
        p += [(p[-1][0] + E, rp), (100.0, rp)]
    return p


def ring(z0, z1, r0, r1=None):
    return [(z0, r0), (z1, r0 if r1 is None else r1)]


F = {
    # what matters in b024
    "no_taper": bore(FRONT, [ring(41, 66, 0.52)]),
    "no_pocket": bore(FRONT, [NECK + [(100.0, 0.30)]]),
    "no_front": bore([(12.0, 1.0), (15.0, 0.75)], [NECK]),
    # rim: a sacrificial ring takes the direct stream, the neck only its splash
    "ring80": bore(FRONT, [NECK, ring(80, 88, 0.37, 0.34)]),
    "ring75": bore(FRONT, [NECK, ring(75, 90, 0.38, 0.33)]),
    "ring80_open": bore(FRONT, [ring(41, 66, 0.66, 0.47), ring(80, 88, 0.37, 0.34)]),
    "rings3": bore(FRONT, [ring(41, 54, 0.66, 0.55), ring(60, 70, 0.46, 0.42), ring(80, 88, 0.37, 0.34)]),
    # rim: one neck, its rim at the waist, closed to the far lip
    "long": bore(FRONT, [ring(41, 90, 0.66, 0.34)]),
    "long_deep": bore([(12.0, 2.05), (15.0, 1.97), (49.9, 1.35)], [ring(50, 90, 0.60, 0.34)]),
    # lip: a visor ring in the open front catches the splash before it crosses
    "visor25": bore([(12.0, 2.05), (15.0, 1.97), (24.0, 1.75)], [ring(24.1, 28, 1.0), NECK], rp=1.6),
    # lip: more tungsten at the mouth, or its thin part cut away
    "lip_thick": bore([(12.0, 1.70), (15.0, 1.65), (40.9, 1.35)], [NECK]),
    "lip_cut": bore([(18.0, 2.75), (20.0, 2.65), (40.9, 1.35)], [NECK]),
    # slope: the direct stream meets a step instead of grazing it
    "steps": bore([(12.0, 2.05), (30.0, 1.97), (30.1, 1.6), (40.9, 1.6)], [NECK]),
    # face: a funnel spreads the shower that starts there over 10 cm of depth
    "funnel": bore([(12.0, 2.05), (15.0, 1.97), (40.9, 1.35), (51.0, 0.60)], [ring(51.1, 66, 0.56, 0.41)]),
    # face: the same neck 9 cm deeper, where the wall is 1.6 cm thicker
    "deep": bore([(12.0, 2.05), (15.0, 1.97), (49.9, 1.35)], [ring(50, 75, 0.66, 0.41)]),
    "deep_ring": bore([(12.0, 2.05), (15.0, 1.97), (49.9, 1.35)], [ring(50, 72, 0.62, 0.45), ring(82, 90, 0.36, 0.33)]),
}


def shape(name):
    return col.Bore(F[name], name) if name in F else col.design(name)


def run(phys, names):
    for n in names:
        shape(n).check()
    for n in names:
        hs.run(phys, [n], bores={n: shape(n)})
        print(n, "done", flush=True)


def table(phys):
    """Ratios to k4geo and, paired on the same decays, to b024."""
    rec = lambda n: dict(np.load(hs.OUT / phys / n / "result.npz", allow_pickle=True))
    names = [n for n in ["k4geo", "b024", *F] if (hs.OUT / phys / n / "result.npz").exists()]
    recs = {n: rec(n) for n in names}
    to_k4 = hs.ratios(recs) if "k4geo" in recs else None
    to_b = hs.ratios({"b024": recs["b024"], **recs})
    out = {}
    print(f"{phys}: relative to b024, same decays" + ("; [to k4geo]" if to_k4 else ""))
    for n in names:
        out[n] = {"points": shape(n).points, "to_b024": to_b[n], "to_k4geo": to_k4 and to_k4[n]}
        print(f"{n:12s}" + "  ".join(
            f"{k[:8]} {to_b[n][k][1]:5.2f}+-{to_b[n][k][2]:.2f}" + (f" [{to_k4[n][k][1]:.3f}]" if to_k4 else "")
            for k in ("trk_total", "ecal_n", "ecal_n_intime", "all_n")))
    (Path(col.r2.HERE) / "results" / f"features_{phys}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "list":
        for n in F:
            print(n, shape(n).check().points)
    elif a[0] == "run":
        run(a[1], a[2:] or list(F))
    else:
        table(a[1])
