"""More polyethylene in a slim nozzle, against the neutrons that n6y lets out between 0.6 and 2 m.

p<angle>_<share>_<clad>_<start>: the bore of n<angle>y; from <start> cm on, <share> % of the wall outside
the pockets (radius 1.65 cm) is borated polyethylene under <clad> cm of tungsten. Behind 2.2 m the layers
of n<angle>y take over. The runs record neutrons too and every arrival time up to 1 us, in work/pool_n/.

    python3 poly.py list p6_40_1_62
    POOL_N=800 python3 poly.py run std k4geo n6y p6_40_1_62
    POOL_N=800 python3 poly.py table std              # results/poly_std.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import hotspots as hs
import leak_totals as LT
import narrow
import nozzle as nzm
import pool as P
import search

hs.LINEAGE.update(lineage_pdg=[22, 11, -11, 2112], lineage_max_ns=round(hs.T_IP + 1000))
OUT, POCKET = P.r2.WORK / "pool_n", 1.65
RES = Path(__file__).resolve().parent / "results"


class Tip(narrow.Tip):
    def __init__(self, points, angle, share, clad, start, label=""):
        super().__init__(points, angle, label, layered=True)
        self.share, self.clad, self.start = share, clad, start

    def to_dict(self):
        return {**super().to_dict(), "poly": [self.share, self.clad, self.start]}

    def layers(self):
        old, o, a = super().layers(), self.outer, self.start
        bore = lambda z: nzm._interp(self.points, z)
        t = lambda z: self.share / 100 * (o(z) - POCKET - self.clad)
        zs = sorted({a, 100.0, 200.0, *np.arange(np.ceil(a / 10) * 10, 200, 20)})
        new = [(z, o(z) - self.clad - t(z), o(z) - (self.clad or 0.01)) for z in zs]          # the polyethylene
        core = lambda z: float(np.interp(z, zs, [q[1] for q in new])) - 0.01
        tail = lambda k: [q for q in old[k] if q[0] >= 220]
        z1 = sorted({q[0] for q in self.points if q[0] < a} | {self.points[0][0], a})
        z2 = sorted({q[0] for q in self.points if a < q[0] <= 200} | set(zs))
        out = {"TipW": [(z, bore(z), o(z)) for z in z1] + [(z, bore(z), core(z)) for z in z2],
               "BackW": [(200.0, narrow.K4.r_bore(200.0), core(200.0)), *tail("BackW")],
               "BackBCH": [*new, *tail("BackBCH")]}
        if self.clad:
            out["BackWCladding"] = [(z, r + 0.005, o(z)) for z, _, r in new] + tail("BackWCladding")
        else:                                                                       # bare up to 2 m, then the old cladding
            out["BackWCladding"] = [(200.0, o(200.0) - 0.005, o(200.0)), *tail("BackWCladding")]
        return out


def tip(name):
    if name[0] != "p":
        return narrow.tip(name) if name != "k4geo" else P.stored(name)
    a, *q = name[1:].split("_")
    return Tip(narrow.tip(f"n{a}y").points, float(a), *map(float, q), name)


def table(phys):
    names = sorted(p.parent.name for p in (OUT / phys).glob("*/shape.json"))
    P.OUT, keep = OUT, P.OUT
    (OUT / "pool.npz").exists() or (OUT / "pool.npz").symlink_to(keep / "pool.npz")
    ref, L = P.score(OUT / phys / "k4geo"), {n: LT.score((phys, n)) for n in names}
    rng = np.random.default_rng(3)
    b = {s: rng.poisson(1.0, (300, len(L["k4geo"]["neq"][s]))).astype("f4") for s in "pr"}
    bt = lambda x: b["p"] @ x["p"] + b["r"] @ x["r"]
    out = {}
    for n in names:
        r = {k: list(v[1:3]) for k, v in P.ratio(P.score(OUT / phys / n), ref).items() if k in search.GOAL}
        r |= {k: [float(sum(v[s].sum() for s in "pr") / sum(L["k4geo"][k][s].sum() for s in "pr")), float((bt(v) / bt(L["k4geo"][k])).std())] for k, v in L[n].items()}
        out[n] = r
        print(f"{n:12s}" + "  ".join(f"{k} {v[0]:.2f}+-{v[1]:.2f}" for k, v in r.items() if k not in ("neq inside 60 cm", "neq beyond 2 m", "photon energy")))
    (RES / f"poly_{phys}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "list":
        for n in a[1:]:
            t = tip(n).check()
            assert not narrow.overlaps(t.gdml()), narrow.overlaps(t.gdml())
            print(n, {k: [tuple(round(float(x), 2) for x in q) for q in v if 60 < q[0] < 240] for k, v in t.layers().items() if k != "TipW"})
    elif a[0] == "run":
        for n in a[2:]:
            P.run(a[1], {n: tip(n).check()}, out=OUT / a[1])
    else:
        table(a[1])
