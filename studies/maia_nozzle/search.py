"""Twelve-parameter search of the bore to 2 m, on the large electron sample.

Built from what the hot spots and the one-change tests showed: a ring as tight
as the beam allows, a carved pocket upstream of it, a neck, an open front.

  zd, dl, flare   the ring: its downstream end, length, and opening towards the IP
  lp              length of the pocket upstream of it, then the 5 sigma funnel
  zt              where the nozzle's tip starts (its lip hugs the 10 degree cone)
  z2, l2          a second tight ring inside that pocket: front and length (< 3 cm: none)
  z0, ln          the neck: its front and its length
  rim, dr         the neck: radius at its back rim, and how much wider at the front
  rf              radius of the front where it meets the neck (above 2 cm: undercut behind the lip)

Loss = mean of ln(tracker hits), ln(ECAL hits) and ln(ECAL hits in time with a
collision, which no timing cut removes), relative to b024 on the same decays. Gaussian process on all shapes run so far (waist.py's included when
they fit the parametrisation), one new shape at a time by Thompson sampling.

    python3 search.py run 40                 # up to 40 shapes; resumes
    python3 search.py show
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

import pool as P
import waist
from waist import sc

NAMES = ("zd", "dl", "flare", "lp", "z0", "ln", "rim", "dr", "rf", "z2", "l2", "zt")
LO = np.array([75.0, 8.0, 0.00, 0.0, 30.0, 5.0, 0.31, 0.00, 0.8, 110.0, 0.0, 12.0])
HI = np.array([150.0, 40.0, 0.25, 100.0, 60.0, 46.0, 0.60, 0.40, 4.0, 185.0, 25.0, 32.0])
SEEDS = {   # the hand-drawn shapes in these coordinates
    "b024": (100, 1, 0, 0, 41, 25, .41, .25, 1.35), "ring90_105": (90, 15, 0, 45, 41, 25, .41, .25, 1.35),
    "thick90": (90, 10, 0, 0, 41, 25, .41, .25, 1.35), "ring90_110_200": (90, 20, 0, 90, 41, 25, .41, .25, 1.35),
    "ring105": (100, 5, 0, 45, 41, 25, .41, .25, 1.35), "ring115": (100, 15, 0, 35, 41, 25, .41, .25, 1.35),
    "ring125": (115, 15, 0, 20, 41, 25, .41, .25, 1.35), "ring150": (140, 10, 0, 50, 41, 25, .41, .25, 1.35),
    "horn": (75, 30, .15, 45, 41, 25, .41, .25, 1.35), "thin97": (97, 4, 0, 49, 41, 25, .41, .25, 1.35),
    "neck_tight": (90, 15, 0, 45, 41, 25, .36, .24, 1.35), "neck_short": (90, 15, 0, 45, 41, 13, .50, .12, 1.35)}
SEEDS = {n: (*v, 145, 0, 12) for n, v in SEEDS.items()}
SEEDS["rings"] = (95, 10, 0, 85, 41, 25, .41, .25, 1.35, 140, 10, 12)
GOAL = ("trk_total", "ecal_n", "ecal_n_intime")
OUT = P.OUT / "std"
N_REST = 4
LOG = Path(P.r2.HERE) / "results" / "search_std.json"


def points(v):
    p = dict(zip(NAMES, v))
    zu = p["zd"] + p["dl"]
    ring = [(p["zd"], sc(p["zd"]) + p["flare"])] + ([(100.0, 0.3)] if p["zd"] < 100 < zu else []) + [(zu, sc(zu))]
    blocks = [[(p["z0"], p["rim"] + p["dr"]), (p["z0"] + p["ln"], p["rim"])]]
    end = zu + p["lp"]
    if p["lp"] < 2:                              # no pocket: the funnel starts at the ring
        blocks.append(ring + [(200.0, sc(200.0))])
    else:
        blocks.append(ring)
        if p["l2"] >= 3:
            blocks.append([(p["z2"], sc(p["z2"])), (p["z2"] + p["l2"], sc(p["z2"] + p["l2"]))])
        if end < 195:
            blocks.append([(end, sc(end)), (200.0, sc(200.0))])
    lip = np.tan(np.radians(10)) * p["zt"] - 0.066
    front = [(p["zt"], lip), (p["zt"] + 3.0, lip - 0.08), (p["z0"] - 0.1, p["rf"])]
    return [(round(float(z), 3), float(r)) for z, r in waist.bore(blocks, front)]


def tip(v, label=""):
    return waist.Tip(points(v), label=label)


def legal(v):
    p = dict(zip(NAMES, v))
    if p["zt"] + 5 > p["z0"] or p["z0"] + p["ln"] > p["zd"] - 4 or p["rim"] + p["dr"] > p["rf"] or p["zd"] + p["dl"] > 190:
        return False
    if p["l2"] >= 3 and not (p["zd"] + p["dl"] + 4 < p["z2"] and p["z2"] + p["l2"] + 4 < min(p["zd"] + p["dl"] + p["lp"], 200)):
        return False
    try:
        tip(v).check()
    except AssertionError:
        return False
    return True


def loss(rec, ref, n_boot=400):
    rng = np.random.default_rng(3)
    b = {s: rng.poisson(1.0, (n_boot, len(ref[s]["ecal_n"]))).astype(np.float32) for s in "pr"}

    def f(k):
        t = lambda x: x["r"][k].sum() + x["scale"] * x["p"][k].sum()
        u = lambda x: b["r"] @ x["r"][k] + x["scale"] * (b["p"] @ x["p"][k])
        return np.log(t(rec) / t(ref)), np.log(u(rec) / u(ref))
    q = [f(k) for k in GOAL]
    return float(np.mean([a for a, _ in q])), float(np.mean([v for _, v in q], axis=0).std())


def evals():
    """[(name, vector, loss, error)] of everything finished, scores cached."""
    done = json.loads(LOG.read_text()) if LOG.exists() else {}
    for e in done.values():
        e["vector"] += [12.0] * (len(NAMES) - len(e["vector"]))
    ref = None
    mine = {d.name: json.loads((d / "vector.json").read_text()) for d in OUT.glob("s[0-9]*") if (d / "vector.json").exists()}
    mine = {n: v + [12.0] * (len(NAMES) - len(v)) for n, v in mine.items()}           # before zt was added
    for n, v in {**SEEDS, **mine}.items():
        if n in done or not (OUT / n / "shape.json").exists():
            continue
        ref = ref or P.score(OUT / "b024")
        rec = P.score(OUT / n)
        l, s = loss(rec, ref)
        done[n] = {"vector": list(map(float, v)), "loss": l, "error": s, "to_b024": P.ratio(rec, ref),
                   "points": json.loads((OUT / n / "shape.json").read_text())["points"]}
        LOG.write_text(json.dumps(done, indent=1))
    return done


def fit(done):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    X = np.array([(np.array(e["vector"]) - LO) / (HI - LO) for e in done.values()])
    y = np.array([e["loss"] for e in done.values()])
    y = np.where(y > 0.3, 0.3 + 0.3 * np.tanh((y - 0.3) / 0.3), y)         # how bad a bad shape is does not matter
    s = np.array([max(e["error"], 0.05) for e in done.values()])      # b024 against itself has none
    k = ConstantKernel(0.3, (1e-2, 1e1)) * Matern(np.full(len(LO), 0.5), (0.1, 10.0), nu=2.5)
    m = y.mean()
    gp = GaussianProcessRegressor(k, alpha=s ** 2, n_restarts_optimizer=5, random_state=0).fit(X, y - m)
    return gp, X, m


def propose(done, rng):
    gp, X, _ = fit(done)
    snap = lambda v: np.round(LO + v * (HI - LO), 3)           # what is stored is what is checked
    best = np.clip(X[np.argsort(gp.predict(X))[:5]], 0, 1)
    c = []
    while len(c) < 600:                  # around the best five; about half the parameters move
        v = best[rng.integers(len(best))] + rng.normal(0, 0.15, len(LO)) * (rng.random(len(LO)) < 0.5)
        v = np.clip(v, 0, 1)
        if legal(snap(v)):
            c.append(v)
    c = np.array(c)
    draw = gp.sample_y(c, 1, random_state=int(rng.integers(1 << 30)))[:, 0]
    return snap(c[np.argmin(draw)])


def show():
    done = evals()
    gp, X, m = fit(done)
    mu, sd = gp.predict(X, return_std=True)
    for i in np.argsort(mu):
        n, e = list(done.items())[i]
        r = e["to_b024"]
        print(f"{n:15s} loss {e['loss']:6.2f}+-{e['error']:.2f} model {mu[i] + m:6.2f}+-{sd[i]:.2f}  "
              f"ecal {r['ecal_n'][1]:.2f}+-{r['ecal_n'][2]:.2f} trk {r['trk_total'][1]:.2f}+-{r['trk_total'][2]:.2f} "
              f"in time {r['ecal_n_intime'][1]:.2f}  " + " ".join(f"{k}={v:.3g}" for k, v in zip(NAMES, e["vector"])))
    print("length scales", dict(zip(NAMES, gp.kernel_.k2.length_scale.round(2))))


def run(budget):
    for i in range(budget):
        name = f"s{i:03d}"
        d = OUT / name
        if (d / "shape.json").exists():
            continue
        if (d / "vector.json").exists():         # interrupted: the same shape again
            v = json.loads((d / "vector.json").read_text())
            v += [12.0] * (len(NAMES) - len(v))
        else:
            v = propose(evals(), np.random.default_rng(1000 + i))
            d.mkdir(parents=True, exist_ok=True)
            (d / "vector.json").write_text(json.dumps([float(x) for x in v]))
            v = json.loads((d / "vector.json").read_text())
        P.run("std", {name: tip(v, name)})
        P.rests(name, n=N_REST)                  # the soft part, showered several times: it was the larger error
        e = evals()[name]
        print(f"{name} loss {e['loss']:.2f}+-{e['error']:.2f} ecal {e['to_b024']['ecal_n'][1]:.2f} trk "
              f"{e['to_b024']['trk_total'][1]:.2f} " + " ".join(f"{k}={x:.3g}" for k, x in zip(NAMES, v)), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    run(int(a[1])) if a[0] == "run" else show()
