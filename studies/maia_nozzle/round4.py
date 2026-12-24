"""Round 4: what the search of the bore alone could not try.

What s017 and s022 still let through is mostly bremsstrahlung (88% of the ECAL
photons), and a third of it comes straight off a bare tungsten surface: electrons
of a few MeV, curling in the solenoid, strike the walls of the open front and of
the pockets. The yield goes with Z, so a thin low-Z lining there could stop them
quietly. Also here: a cross of the two best shapes (the surrogate's own minimum),
a third ring near 2 m, and pure tungsten instead of the alloy.

    python3 round4.py list
    python3 round4.py run std x1 g5 ...      # work/pool/<physics>/<name>, 4 showers of the rest
    python3 round4.py table std              # results/round4_std.json, against s017
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import nozzle as nzm
import pool as P
import search
import waist

GAP = 1e-3          # cm between the lining and the tungsten
BACK = 0.03         # cm the lining's holes stand behind the tungsten's


class Tip(waist.Tip):
    """A bore with a lining: {"t": cm, "mat": name, "parts": ["front", "pockets"]}.

    front    the wall of the open front and the neck's face towards the collision point
    pockets  the walls and both end faces of every pocket up to 2 m
    """
    def __init__(self, points, label="", lining=None, material="Tungsten_Alloy"):
        super().__init__([tuple(p) for p in points], label=label)
        self.lining, self.material = lining, material

    def cavities(self):
        """[(name, points, hole before, hole after)]: the open front (always the first
        three points), then every run of the bore wider than 1 cm."""
        p = self.points
        out, run = [("Front", p[:3], None, p[3][1])], []
        for i, a in enumerate(p[3:], 3):
            if a[1] > 1.0:
                run.append(i)
            if run and (a[1] <= 1.0 or i == len(p) - 1):
                out.append((f"Pocket{len(out)}", [p[j] for j in run], p[run[0] - 1][1], a[1] if a[1] <= 1.0 else None))
                run = []
        return out

    def extras(self):
        if not self.lining:
            return []
        t, mat, out = self.lining["t"], self.lining["mat"], []
        for name, run, h0, h1 in self.cavities():
            if ("front" if name == "Front" else "pockets") not in self.lining["parts"]:
                continue
            z0, z1 = run[0][0] + (GAP if h0 else 3.0), run[-1][0] - (GAP if h1 else 0)
            r = lambda z: float(np.interp(z, *zip(*run))) - GAP
            hole = lambda h, z: max(h, waist.sc(z)) + BACK        # the faces stand back: the halo must not graze them
            rim = hole(h1, z1) if h1 else 0.0
            inner = lambda z: min(max(r(z) - t, rim if name == "Front" else 0.0), r(z) - GAP)
            pl = [(z0, hole(h0, z0), r(z0)), (z0 + t, hole(h0, z0 + t), r(z0 + t))] if h0 else [(z0, r(z0) - GAP, r(z0))]
            pl.append((z0 + t, inner(z0 + t), r(z0 + t)))
            pl += [(z, inner(z), r(z)) for z, _ in run if z0 + t < z < z1 - t]
            pl.append((z1 - t, inner(z1 - t), r(z1 - t)))
            if h1:
                pl += [(z, min(hole(h1, z), r(z) - GAP), r(z)) for z in (z1 - t, z1)]
            out.append((f"Lining{name}", mat, pl))
        return out

    def check(self):
        super().check()
        for name, _, pl in self.extras():
            for z, a, b in pl:
                assert b > a >= waist.sc(z) - 1e-6, f"{self.label}: {name} at {z}: {a} {b}"
        return self

    def to_dict(self):
        return {**super().to_dict(), "lining": self.lining, "material": self.material}


def pts(name):
    return json.loads((P.OUT / "std" / name / "shape.json").read_text())["points"]


def shapes():
    S17, S22 = pts("s017"), pts("s022")
    v17 = json.loads((P.OUT / "std" / "s017" / "vector.json").read_text())
    front22 = [*v17[:7], 0.24, 0.8, *v17[9:11], 20.0]
    g = lambda t, *parts, mat="Graphite": {"t": t, "mat": mat, "parts": list(parts)}
    return {
        "x1": Tip(search.points([82.4, 34.3, 0.1, 60.6, 46.6, 23.15, 0.32, 0.31, 1.0, 139.4, 11.8, 20.8]), "x1"),
        "x2": Tip(search.points(front22), "x2"),
        "g5": Tip(S17, "g5", g(0.5, "front", "pockets")),
        "g5_s022": Tip(S22, "g5_s022", g(0.5, "front", "pockets")),
        "third": Tip([p for p in S17 if p[0] < 199] + [(172.0, 1.65), (172.1, waist.sc(172.1)), (195.0, waist.sc(195.0)), (195.1, 1.65), (200.0, 1.65)], "third"),
        "pure": Tip(S17, "pure", material="Tungsten_Pure"),
    }


def run(phys, names):
    s = shapes()
    for n in names:
        P.run(phys, {n: s[n]})
        P.rests(n, phys, n=4)


def table(phys):
    ref = P.score(P.OUT / phys / "s017")
    out = {}
    for n in ("s017", "s022", *shapes()):
        d = P.OUT / phys / n
        if not (d / "rest4").exists():
            continue
        r = P.score(d)
        l, s = search.loss(r, ref)
        out[n] = {**P.ratio(r, ref), "loss": [l, s]}
        print(f"{n:9s} all three {np.exp(l):.2f}+-{np.exp(l) * s:.2f}  " + "  ".join(f"{k} {out[n][k][1]:.2f}+-{out[n][k][2]:.2f}" for k in P.KEYS))
    (Path(P.r2.HERE) / "results" / f"round4_{phys}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "list":
        for n, t in shapes().items():
            t.check()
            print(n, [(z, round(r, 3)) for z, r in t.points], *[(e[0], [tuple(round(float(x), 3) for x in q) for q in e[2]]) for e in t.extras()])
    elif a[0] == "run":
        run(a[1], a[2:] or list(shapes()))
    else:
        table(a[1])
