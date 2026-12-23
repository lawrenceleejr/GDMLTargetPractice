"""Bayesian search over the two-stage bore of collimate.py.

Seven numbers draw the bore from the mouth to the 3 mm waist at 1 m:
  r15, rf    open front: radius at 15 cm and just before the neck
  z0, L      where the neck starts, and its length
  rn, rn2    neck radius at its start and at its end
  rp         radius of the pocket between the neck and the waist
Loss: log of the mean of tracker hits and ECAL photons relative to k4geo, on
the same 2000 decays for every shape. Four shapes per batch, ~15 minutes.

    python3 collimate_bo.py run --budget 24
    python3 collimate_bo.py report
"""
import argparse
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import qmc

import collimate as col
import occupancy as occ
import shape
import staged

NAMES = ("r15", "rf", "z0", "L", "rn", "rn2", "rp")
# b000-b023 were drawn with rf >= 1.0, L <= 35 and rn <= 0.70. 62% of what the best
# of them (b020) still lets into the ECAL comes sideways through the 4-5 cm wall
# at 30-60 cm, so the later ones may keep more tungsten in front of the neck.
LO = np.array([1.1, 0.7, 30.0, 3.0, 0.30, 0.30, 0.6])
HI = np.array([2.1, 3.5, 65.0, 45.0, 0.85, 0.70, 4.0])
# b020 changed by hand to thicken that wall: tried first in the wider ranges
PICKS = {24: [(1.97, 1.35, 41, 25, .66, .41, 1.65), (1.97, 0.80, 34.4, 31.2, .66, .41, 1.65),
              (1.97, 0.80, 41, 25, .66, .41, 1.65), (1.60, 0.90, 41, 40, .66, .40, 1.65)]}
OUT = col.RUNS / "bo"
EVALS = OUT / "evals.json"
# the hand-drawn members of the family (their mouths differ by < 1 mm)
SEEDS = {"open50": (1.6, 1.6, 49, 11, .6, .6, 1.5), "open60": (1.6, 1.6, 60, 12, .6, .6, 1.5),
         "wide60": (2.05, 3.2, 60, 12, .6, .6, 1.5), "wide50": (2.05, 3.2, 49, 11, .6, .6, 1.5),
         "open38": (1.6, 1.6, 38, 22, .6, .6, 1.5), "long50": (1.6, 1.6, 49, 31, .6, .6, 1.5),
         "tight50": (1.6, 1.6, 49, 11, .5, .5, 1.5), "mouth50": (2.05, 2.05, 49, 11, .6, .6, 1.5),
         "open30": (1.6, 1.6, 30, 30, .6, .6, 1.5)}


def bore(x):
    r15, rf, z0, L, rn, rn2, rp = map(float, x)
    z1 = min(z0 + L, 95.0)
    front = [(12.0, min(2.05, r15 + 0.4)), (15.0, r15)]
    rf = min(rf, shape.r_out(z0 - 0.1) - 0.3)
    pts = front + [(z0 - 0.1, rf), (z0, rn), (z1, rn2), (z1 + 0.1, rp), (100.0, rp)]
    return col.Bore(pts, "bo")


def legal(x):
    try:
        bore(x).check()
        return True
    except AssertionError:
        return False


def load():
    return json.loads(EVALS.read_text()) if EVALS.exists() else []


class Scorer:
    def __init__(self):
        self.n = int(np.load(col.STAGE / "fixed.npz")["n_events"])
        self.tb = occ.bunch_times(col.r2.SRC / "source.hepmc")
        self.ref = self.pe(dict(np.load(col.RUNS / "k4geo" / "result.npz", allow_pickle=True)))
        self.boot = np.random.default_rng(5).integers(0, self.n, (300, self.n))

    def pe(self, rec):
        return col.shadow.score(rec, self.tb, self.n)

    def __call__(self, rec):
        p = self.pe(rec)
        r = {k: float(p[k].sum() / self.ref[k].sum()) for k in col.KEYS}
        b = [p[k][self.boot].sum(1) / self.ref[k][self.boot].sum(1) for k in ("trk_total", "ecal_n")]
        L = math.log(0.5 * (r["trk_total"] + r["ecal_n"]))
        return L, float(np.std(np.log(0.5 * (b[0] + b[1])))) ** 2, r, [float(v.std()) for v in b]


def fit(X, y):
    """Shapes share their decays, so shape-to-shape noise is well below the
    bootstrap error of either one; the GP fits it as a white term."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(np.full(len(NAMES), 0.5), (0.1, 20.0), nu=2.5) \
        + WhiteKernel(0.02, (1e-3, 0.5))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=6, random_state=0).fit(X, y)


def propose(gp, X, q, rng):
    c = qmc.Sobol(len(NAMES), seed=int(rng.integers(1 << 30))).random(1024)
    best = X[np.argsort(gp.predict(X))[:4]]
    near = np.clip(best[rng.integers(0, 4, 512)] + rng.normal(0, 0.1, (512, len(NAMES))), 0, 1)
    c = np.vstack([c, near])
    c = c[[legal(LO + u * (HI - LO)) for u in c]]
    draws = gp.sample_y(c, n_samples=q, random_state=int(rng.integers(1 << 30)))
    picks = []
    for j in range(q):
        picks.append(next(i for i in np.argsort(draws[:, j]) if i not in picks))
    return c[picks]


def run(budget, q=4):
    OUT.mkdir(parents=True, exist_ok=True)
    staged.STAGEA = col.STAGE
    staged.split_tipzone(1)
    sc, ev = Scorer(), load()
    if not ev:
        for name, x in SEEDS.items():
            L, var, r, sd = sc(dict(np.load(col.RUNS / name / "result.npz", allow_pickle=True)))
            ev.append({"tag": name, "x": list(map(float, x)), "loss": L, "var": var, "ratios": r, "sd": sd})
        EVALS.write_text(json.dumps(ev, indent=1))
    n0 = len(SEEDS)

    def do(tx):
        tag, x = tx
        t = time.time()
        L, var, r, sd = sc(staged.evaluate_tip(bore(x), OUT / tag))
        return {"tag": tag, "x": list(map(float, x)), "loss": L, "var": var, "ratios": r, "sd": sd,
                "seconds": time.time() - t}

    while len(ev) - n0 < budget:
        X = (np.array([e["x"] for e in ev]) - LO) / (HI - LO)
        gp = fit(X, np.array([e["loss"] for e in ev]))
        k = len(ev) - n0
        us = (np.array(PICKS[k]) - LO) / (HI - LO) if k in PICKS else \
            propose(gp, np.clip(X, 0, 1), q, np.random.default_rng(100 + len(ev)))
        with ThreadPoolExecutor(q) as pool:
            new = list(pool.map(do, [(f"b{k + i:03d}", LO + u * (HI - LO)) for i, u in enumerate(us)]))
        ev += new
        EVALS.write_text(json.dumps(ev, indent=1))
        b = min(ev, key=lambda e: e["loss"])
        print(f"{time.strftime('%H:%M')} {len(ev) - n0}/{budget}: batch "
              f"{[(round(e['ratios']['trk_total'], 2), round(e['ratios']['ecal_n'], 2)) for e in new]}; "
              f"best {b['tag']} trk {b['ratios']['trk_total']:.3f} ecal {b['ratios']['ecal_n']:.3f}", flush=True)


def report():
    ev = load()
    X = (np.array([e["x"] for e in ev]) - LO) / (HI - LO)
    gp = fit(X, np.array([e["loss"] for e in ev]))
    mu = gp.predict(X)
    out = {"n": len(ev), "kernel": str(gp.kernel_), "names": NAMES,
           "ranked": [{**ev[i], "mu": float(mu[i]), "points": bore(ev[i]["x"]).points} for i in np.argsort(mu)]}
    (col.r2.HERE / "results" / "collimate_bo.json").write_text(json.dumps(out, indent=1))
    print(out["kernel"])
    for e in out["ranked"][:10]:
        print(f"{e['tag']:8s} model {math.exp(e['mu']):.3f} seen {math.exp(e['loss']):.3f}  "
              f"trk {e['ratios']['trk_total']:.3f}+-{e['sd'][0]:.3f} ecal {e['ratios']['ecal_n']:.3f}+-{e['sd'][1]:.3f} "
              f"intime {e['ratios']['ecal_n_intime']:.3f}  " + " ".join(f"{n}={v:.2f}" for n, v in zip(NAMES, e["x"])))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--budget", type=int, default=24)
    a = ap.parse_args()
    run(a.budget) if a.cmd == "run" else report()
