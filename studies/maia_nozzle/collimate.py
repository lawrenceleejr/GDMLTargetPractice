"""Two-stage collimation inside the nozzle tip.

The shadowed bores of shadow.py are 4-13x WORSE than k4geo. Projecting each
leaked photon back to the tungsten it came from shows why: a bore that narrows
towards the IP makes the two mouths (|z| = 10-15 cm, 1-2 cm of tungsten) the
tightest thing the 1 m waist can see, and the showers leaving the edge of the
waist, which a ray trace of the primaries does not have, land there.

An accelerator solves this with stages. The waist (3 mm at 1 m) is the primary
collimator. A neck, slightly wider so the direct fan misses it, stops the
shower from the waist's edge; it belongs where the cone is thick. Everything
between the neck and the IP stays open, so nothing thin faces the spray. e030
found a version of this by itself (5.6 mm neck at 50 cm), but its bore slopes
from the mouth to the neck and 80% of what it still leaks comes off that slope.

To try shapes quickly the staging cut moves in to 1 m: the k4geo section at
1-2 m is simulated once.

    python3 collimate.py stage            # once: stageA3's particles to |z| = 1 m
    python3 collimate.py run NAME...      # one core per shape
    python3 collimate.py table            # results/collimate.json

Environment: CONE=8 puts every bore in an 8-degree cone (solid tungsten out to
where it meets the k4geo surface, no liner at 1-2 m); its 1-2 m section needs
its own `stage`. DECAYS=fresh uses work/source_fresh, decays no shape was
chosen on (`python3 round2.py`'s stage A for it: `collimate.py stageA`).
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

import nozzle as nzm
import occupancy as occ
import round2 as r2
import shadow
import shape
import staged
from hepmc_io import read_events, write_events

r2.use_round3()
CONE = float(os.environ.get("CONE", 10))
DECAYS = os.environ.get("DECAYS", "")
if DECAYS:
    r2.SRC, r2.CHUNKS = r2.WORK / f"source_{DECAYS}", r2.WORK / f"chunks_{DECAYS}"
    r2.STAGEA = r2.WORK / f"stageA3_{DECAYS}"
SRC_A = r2.STAGEA                       # cut at 2 m
TAG = (f"_{DECAYS}" if DECAYS else "") + (f"_{CONE:g}deg" if CONE != 10 else "")
STAGE = r2.WORK / f"stageA3_100{TAG}"   # cut at 1 m
RUNS = r2.WORK / f"collimate{TAG}"
REF = r2.WORK / ("collimate" + (f"_{DECAYS}" if DECAYS else "")) / "k4geo"   # always k4geo, 10 deg
K4 = nzm.Nozzle()
R_WAIST = 0.3


@dataclass
class Bore:
    """Bore [(z, r)...] from the mouth to 1 m; the k4geo waist follows."""
    points: list
    label: str = ""

    def polycone(self, angle_deg=10.0):
        return [(z, r, shape.r_out(z, angle_deg)) for z, r in self.points]

    def check(self):
        assert self.points[-1][0] == 100.0
        for z in np.minimum(np.arange(self.points[0][0], 100.01, 0.1), 100.0):
            r = nzm._interp(self.points, z)
            assert r >= R_WAIST - 1e-9, f"{self.label}: beam cut at {z}"
            assert z < 15 or shape.r_out(z) - r >= 0.3 - 1e-6, f"{self.label}: thin wall at {z}"
            assert shape.r_out(z) - r > -1e-6, f"{self.label}: no wall at {z}"
        return self

    def to_dict(self):
        return {"points": self.points, "label": self.label}


def cone_gdml(bore):
    """The staged geometry in a narrower cone (bore None: |z| < 1 m absorbs).
    `Detector` still starts at the k4geo surface, so leaks are counted at the
    same place; the space freed by the narrower cone is vacuum."""
    out = lambda z: min(shape.r_out(z, CONE), K4.r_out(z))
    zs = [100.0 + 5 * i for i in range(21)]
    mid = [(z, K4.r_bore(z), out(z)) for z in zs]
    solids, vols, places = [], [], []

    def add(name, mat, planes, mirror):
        solids.append(nzm._polycone(name + "_s", planes, mirror))
        vols.append(f'    <volume name="{name}"><materialref ref="{mat}"/><solidref ref="{name}_s"/></volume>')
        places.append(f'      <physvol name="{name}_pv"><volumeref ref="{name}"/></physvol>')

    for side, mirror in (("right", False), ("left", True)):
        add(f"MidW_{side}", "Tungsten_Alloy", mid, mirror)
        if bore is not None:
            add(f"TipW_{side}", "Tungsten_Alloy", bore.polycone(CONE), mirror)
    if bore is None:
        z0 = 6.0
        add("TipZone", "Vacuum", [(-100.0, 0.0, out(100.0)), (-z0, 0.0, 1.0), (z0, 0.0, 1.0),
                                  (100.0, 0.0, out(100.0))], False)
    # drop round 2's own 2 m TipZone, add ours
    import re
    g = r2.gdml(None)
    g = re.sub(r'\s*<polycone name="TipZone_s".*?</polycone>', "", g, flags=re.S)
    g = re.sub(r'\s*<volume name="TipZone">.*?</volume>', "", g, flags=re.S)
    g = re.sub(r'\s*<physvol name="TipZone_pv">.*?</physvol>', "", g, flags=re.S)
    assert "TipZone" not in g
    g = g.replace("\n  </solids>", "\n" + "\n".join(solids) + "\n  </solids>")
    g = g.replace("  <structure>\n", "  <structure>\n" + "\n".join(vols) + "\n")
    return g.replace('<solidref ref="World_s"/>\n', '<solidref ref="World_s"/>\n' + "\n".join(places) + "\n")


def geometry(bore):
    return shape.gdml(bore) if CONE == 10 else cone_gdml(bore)


def in_cone(points):
    """The same bore with its mouth trimmed to the narrower cone."""
    pts = [(z, min(r, shape.r_out(z, CONE) - (0.3 if z >= 15 else 0.02))) for z, r in points]
    return Bore(pts)


def neck(z0, z1, r_neck, front, r_back=1.5):
    """Open bore `front`, a blunt neck at z0..z1, a pocket behind it to 1 m."""
    return front + [(z0, r_neck), (z1, r_neck), (z1 + 0.1, r_back), (100.0, r_back)]


def e030():
    t = next(e for e in json.loads((r2.HERE / "results" / "bo_evals.json").read_text())
             if e["tag"] == "e030")["tip"]
    return [(t["z_tip"], t["r_mouth"])] + [(float(z), t[f"r{z}"]) for z in (15, 30, 50, 75, 100)]


MOUTH = [(11.5, 1.95), (15.0, 1.6)]
DESIGNS = {
    "k4geo": Bore([(6.0, 1.0), (15.0, 0.6), (100.0, 0.3)], "k4geo"),
    "e030": Bore(e030(), "e030"),
    # e030's neck, with the slope in front of it cut away to a face
    "open50": Bore(neck(49.0, 60.0, 0.6, MOUTH + [(48.9, 1.6)]), "neck 49-60 cm, open front"),
    # the same neck 11 cm deeper
    "open60": Bore(neck(60.0, 72.0, 0.6, MOUTH + [(59.9, 1.6)]), "neck 60-72 cm, open front"),
    # as wide in front as the cone allows
    "wide60": Bore(neck(60.0, 72.0, 0.6, [(12.0, 2.0), (15.0, 2.05), (30.0, 3.2), (59.9, 3.2)]),
                   "neck 60-72 cm, wide front"),
    # e030's slope, but down to the deeper neck
    "slope60": Bore(neck(60.0, 72.0, 0.6, [(11.5, 1.95), (15.0, 1.5)]), "neck 60-72 cm, sloped front"),
    # open50 cut its leak to 0.20 (ECAL) and open60 did not: the shower that
    # gets past a neck spreads on its way to the far mouth, so depth costs reach
    "wide50": Bore(neck(49.0, 60.0, 0.6, [(12.0, 2.0), (15.0, 2.05), (30.0, 3.2), (48.9, 3.2)]),
                   "neck 49-60 cm, wide front"),
    "open38": Bore(neck(38.0, 60.0, 0.6, MOUTH + [(37.9, 1.6)]), "neck 38-60 cm, open front"),
    "long50": Bore(neck(49.0, 80.0, 0.6, MOUTH + [(48.9, 1.6)]), "neck 49-80 cm, open front"),
    "tight50": Bore(neck(49.0, 60.0, 0.5, MOUTH + [(48.9, 1.6)]), "5 mm neck 49-60 cm, open front"),
    "mouth50": Bore(neck(49.0, 60.0, 0.6, [(12.0, 2.05), (15.0, 2.05), (48.9, 2.05)]),
                    "neck 49-60 cm, 20 mm front"),
    "open30": Bore(neck(30.0, 60.0, 0.6, MOUTH + [(29.9, 1.6)]), "neck 30-60 cm, open front"),
}


def stage(jobs=4, seed=17):
    """Replay stageA3's 2 m zone particles into k4geo's 1-2 m section, absorbing at |z| = 1 m."""
    fixed = dict(np.load(SRC_A / "fixed.npz"))
    events = list(read_events(SRC_A / "tipzone.hepmc"))
    index = fixed["index"]
    order = np.argsort([-sum(p["e"] for p in e["particles"]) for e in events])
    tasks = []
    for k in range(jobs):
        d = STAGE / f"c{k}"
        d.mkdir(parents=True, exist_ok=True)
        ii = order[k::jobs]
        write_events(d / "in.hepmc", [events[i] for i in ii])
        np.save(d / "idx.npy", index[ii])
        (d / "stageA.gdml").write_text(geometry(None))
        tasks.append((d, staged._cfg("stageA.gdml", "in.hepmc", len(ii), seed + k, ["TipZone", "Detector"])))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda t: staged._gdmltp(t[1], t[0]), tasks))
    keys = ("event", "pdg", "ke", "x", "y", "z", "px", "py", "pz", "t")
    cx = {k: [] for k in keys}
    edep = fixed["edep"].copy()
    tip, tip_idx = [], []
    for d, _ in tasks:
        idx = np.load(d / "idx.npy")
        edep[idx] += staged.ev._edep(d / "run")
        for e in read_events(d / "run" / "out.hepmc", statuses=None):
            i, replay = int(idx[e["number"]]), []
            for p in e["particles"]:
                if abs(p["pdg"]) in staged.NEUTRINOS:
                    continue
                if p["status"] == 1:
                    pm = math.sqrt(p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2) or 1.0
                    replay.append({**p, **{c: p[c] + staged.NUDGE_MM * p["p" + c] / pm for c in "xyz"}})
                else:
                    for key, v in zip(keys, (i, p["pdg"], p["e"] - p["m"], *(p[c] for c in keys[3:]))):
                        cx[key].append(v)
            if replay:
                tip.append({"particles": replay})
                tip_idx.append(i)
    o = np.argsort(tip_idx)
    write_events(STAGE / "tipzone.hepmc", [tip[i] for i in o])
    np.savez_compressed(STAGE / "fixed.npz", index=np.array(tip_idx)[o], n_events=fixed["n_events"], edep=edep,
                        **{f"cx_{k}": np.concatenate([fixed[f"cx_{k}"], np.array(v)]) for k, v in cx.items()})
    print(f"{len(tip)} events, {sum(len(t['particles']) for t in tip)} particles reach |z| < 1 m, "
          f"{sum(p['e'] for t in tip for p in t['particles']) / 1e6:.1f} TeV; "
          f"{len(cx['event'])} more direct detector crossings")


def design(name):
    """A hand-drawn shape, or one the search tried (b000...)."""
    if name in DESIGNS:
        return DESIGNS[name]
    ev = json.loads((r2.HERE / "results" / "collimate_bo.json").read_text())["ranked"]
    return Bore([tuple(p) for p in next(e for e in ev if e["tag"] == name)["points"]], name)


def run(names, jobs=4):
    todo = {}
    for n in names:
        d = design(n)
        todo[n] = in_cone(d.points) if CONE != 10 else d.check()
    evaluate(todo, jobs)


def evaluate(todo, jobs=4):
    """{name: Bore} -> RUNS/name/result.npz"""
    staged.STAGEA = STAGE
    staged.split_tipzone(1)
    if CONE != 10:
        staged.shape = SimpleNamespace(gdml=lambda b, **kw: cone_gdml(b), Tip=shape.Tip)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda n: staged.evaluate_tip(todo[n], RUNS / n), todo))


KEYS = ("trk_total", "ecal_n", "ecal_E", "ecal_n_intime", "all_n")


def table():
    n = int(np.load(STAGE / "fixed.npz")["n_events"])
    tb = occ.bunch_times(r2.SRC / "source.hepmc")
    load = lambda d: shadow.score(dict(np.load(d / "result.npz", allow_pickle=True)), tb, n)
    names = sorted((d.parent.name for d in RUNS.glob("*/result.npz")), key=lambda k: (k != "k4geo", k))
    pe = {k: load(RUNS / k) for k in names}
    ref, out = load(REF), {}
    boot = np.random.default_rng(3).integers(0, n, (400, n))
    print(f"{RUNS.name}, {n} events\n{'design':10s}" + "".join(f"{k:>18s}" for k in KEYS) + "   hits")
    for name, p in pe.items():
        row = {k: (float(p[k].sum() / ref[k].sum()),
                   float((p[k][boot].sum(1) / ref[k][boot].sum(1)).std())) for k in KEYS}
        out[name] = {"points": design(name).points, "ratios": row, "cone_deg": CONE,
                     "counts": {k: float(p[k].sum()) for k in KEYS}}
        print(f"{name:10s}" + "".join(f"{v[0]:10.3f}+-{v[1]:.3f} " for v in row.values())
              + f"  {p['trk_total'].sum():.0f}/{p['ecal_n'].sum():.0f}", flush=True)
    (r2.HERE / "results" / f"{RUNS.name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    {"stageA": r2.stage_a, "stage": stage, "run": lambda: run(sys.argv[2:]), "table": table}[sys.argv[1]]()
