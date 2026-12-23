"""The waist itself, 0.85-2 m from the collision point.

Traced through the whole nozzle, over 90% of the necked tip's hits last
scattered in the 50 cm before the 3 mm waist, more than half in its last 5 cm
and within 0.2 mm of the surface: beam halo grazes the funnel where 1-5 cm of
tungsten is left before the pocket. Here the bore may be carved wider between
the beam's 5 sigma line and 2 m, so the halo meets blunt faces instead. The bore
never goes below the 5 sigma line (3 mm inside 1 m, 3 mrad beyond).

Stage A is round 3's, cut at 2 m; the front and the neck are b024's.

    python3 waist.py list
    python3 waist.py run std ring105 ...      # work/hotspots_2m/<physics>/<name>
    python3 waist.py table std                # results/waist_<physics>.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import features as ft
import hotspots as hs
import nozzle as nzm
import round2 as r2
import shadow

OUT = hs.col.r2.WORK / "hotspots_2m"
sc = nzm.stay_clear
E = 0.1


def bore(blocks, front=ft.FRONT, rp=1.65, end=200.0, rq=None):
    """Front, then tungsten blocks [(z, r), ...]; r None = the 5 sigma line.
    Pockets between them have radius rp inside 1 m and rq (rp) beyond."""
    p = list(front)
    for i, b in enumerate(blocks):
        b = [(float(z), sc(z) if r is None else r) for z, r in b]
        if i:
            a, c = p[-1][0] + E, b[0][0] - E
            r = rp if c <= 100 else (rq or rp)
            p += [(a, r), (c, r)]
        p += b
    if p[-1][0] < end:
        r = rq or rp
        p += [(p[-1][0] + E, r), (end, r)]
    return p


N = [(41.0, 0.66), (66.0, 0.41)]
BACK = [(150, None), (200, None)]


def ring(z0, z1):
    """A block on the 5 sigma line."""
    return [(z0, None)] + ([(100, None)] if z0 < 100 < z1 else []) + [(z1, None)]


def back(z0, z1, dr):
    """A block standing dr behind the 5 sigma line."""
    return [(z, sc(z) + dr) for z in ([z0, 100, z1] if z0 < 100 < z1 else [z0, z1])]


W = {
    "k4geo": [*hs.col.design("k4geo").points, (200.0, sc(200.0))],
    "e030": [*hs.col.design("e030").points, (100.1, sc(100.1)), (200.0, sc(200.0))],   # the first optimum
    "b024": bore([N, [(100, None), (200, None)]]),
    # blunt waist rings, the funnel behind them recessed to 1.5 m
    "ring105": bore([N, ring(100, 105), BACK]),
    "ring115": bore([N, ring(100, 115), BACK]),
    "ring90_105": bore([N, ring(90, 105), BACK]),
    "ring90_110_200": bore([N, ring(90, 110)]),          # recessed to 2 m
    # the funnel as it is, with tungsten behind its last centimetres
    "thick90": bore([N, [(90, None), (100, None), (200, None)]]),
    # several primary rings
    "rings": bore([N, ring(95, 105), ring(140, 150), ring(190, 200)]),
    # the waist further back
    "ring150": bore([N, ring(140, 150)]),
    "ring125": bore([N, ring(115, 130), BACK]),
    # around ring90_105: what its front edge scatters (10-30 mrad) meets ...
    "horn": bore([N, [(75, 0.45), (100, None), (105, None)], BACK]),       # a ring that opens downstream
    "thin97": bore([N, ring(97, 101), BACK]),                              # a short ring, dark behind
    "neck_tight": bore([[(41, 0.60), (66, 0.36)], ring(90, 105), BACK]),   # a tighter neck
    "neck_short": bore([[(41, 0.62), (54, 0.50)], ring(90, 105), BACK]),   # a longer pocket
    "neck_two": bore([[(41, 0.66), (58, 0.48)], [(70, 0.40), (78, 0.36)], ring(90, 105), BACK]),
    # two stages: the edge at 1.5 m or 2 m takes the halo, the waist stands back
    # from the 5 sigma line by dr and only meets what that edge scatters
    "back1": bore([N, back(90, 105, 0.1), ring(150, 170)]),
    "back2": bore([N, back(90, 105, 0.2), ring(150, 170)]),
    "back1_200": bore([N, back(90, 110, 0.1), ring(185, 200)]),
    # the funnel itself stands back behind the edge at 2 m, no pocket
    "funnel1": bore([N, [(100, 0.40), (189.9, sc(189.9) + 0.1), (190, None), (200, None)]]),
}


class Tip(shadow.Tip):
    def check(self):
        """collimate.py's rules: the mouth may end in an edge, 3 mm of wall from 15 cm on."""
        for z in np.minimum(np.arange(self.points[0][0], 200.01, 0.1), 200.0):
            r, out = nzm._interp(self.points, z), self.outer(z)
            assert z < 15 or r >= sc(z) - 1e-6, f"{self.label}: beam cut at {z}: {r}"
            assert out - r >= (0.3 if z >= max(15, self.points[0][0] + 5) else 0) - 1e-6, f"{self.label}: wall {out - r:.2f} cm at {z}"
        return self


def tip(name):
    return Tip(W[name], label=name)


def run(phys, names, jobs=4):
    import boost
    tips = {n: tip(n) for n in names}
    for t in tips.values():
        t.check()
    boost.run(phys, tips, OUT / phys, jobs=jobs)


def table(phys):
    import boost
    load = lambda d: boost.score(d)
    recs = {n: load(OUT / phys / n) for n in ["b024", *(k for k in W if k != "b024")] if (OUT / phys / n / "result.npz").exists()}
    out = {}
    print(f"{phys}, cut at 2 m: hits, and their ratio to b024")
    for n, p in recs.items():
        out[n] = {"points": W.get(n), "to_b024": boost.ratio(p, recs["b024"])}
        boost.show(n, out[n]["to_b024"])
    (Path(r2.HERE) / "results" / f"waist_{phys}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "list":
        for n in W:
            tip(n).check(); print(n, [(z, round(r, 3)) for z, r in W[n]])
    elif a[0] == "run":
        run(a[1], a[2:] or list(W))
    else:
        table(a[1])
