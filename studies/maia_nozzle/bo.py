"""Bayesian optimisation of the nozzle tip (shape.py) on staged simulations.

    python3 bo.py run --budget 64            # resumable; 4 candidates per batch
    python3 bo.py report                     # surrogate summary + figures

Loss (smooth, positive-scale-free):

    L = log( (w_g N_gamma/N_gamma0 + w_n N_n/N_n0 + w_E E/E0) / (w_g + w_n + w_E) )

with N, E the photons, neutrons and energy entering the detector per decay
(stage A + B), normalised to the staged k4geo tip on the same events.
L = 0 is k4geo; L = -0.1 is ~10 % less leak. Default weights 1, 1, 0: the
particle COUNTS reproduce to ~1-4 % between seeds, while the leaked energy
is heavy-tailed (one escaping particle can be 10 % of a sample), so energy
is reported and validated but not optimised on by default.

Surrogate: a Gaussian process on the unit cube (Matern 5/2, one lengthscale
per parameter, per-point noise = that evaluation's bootstrap variance).
Acquisition: batch Thompson sampling -- 4 joint posterior draws over a Sobol
candidate set plus perturbations of the best points, each draw's minimum is
one candidate. The unit cube maps onto shapes that satisfy every constraint
(feasible by construction, so no evaluation is wasted on an illegal shape).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import warnings

import numpy as np
from scipy.stats import qmc

warnings.filterwarnings("ignore", module="sklearn")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import shape  # noqa: E402
import staged  # noqa: E402

BO = staged.WORK / "bo"
DIM = len(shape.NAMES)


# ---------------------------------------------------------------- mapping
def _hi(z):
    return min(shape.r_out(z) - shape.WALL, shape.R_CAP)


def to_tip(u):
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    z_tip = 4.0 + 9.0 * u[0]
    mouth = shape.R_FLOOR + u[1] * (shape.r_out(z_tip) - shape.R_FLOOR)
    rs = [shape.R_FLOOR + uk * (_hi(z) - shape.R_FLOOR) for uk, z in zip(u[2:], shape.Z_CTRL)]
    return shape.Tip(z_tip, mouth, *rs)


def to_unit(tip):
    u = [(tip.z_tip - 4.0) / 9.0,
         (tip.r_mouth - shape.R_FLOOR) / (shape.r_out(tip.z_tip) - shape.R_FLOOR)]
    u += [(r - shape.R_FLOOR) / (_hi(z) - shape.R_FLOOR)
          for r, z in zip((tip.r15, tip.r30, tip.r50, tip.r75, tip.r100), shape.Z_CTRL)]
    return np.array(u)


# ---------------------------------------------------------------- loss
def sums(res, n):
    pe = ev.per_event(res, n)
    return {k: pe[k] for k in ("E", "N_gamma", "N_neutron")}


def loss(res, ref, n, w, n_boot=300, seed=5):
    """(L, var L, ratios) against the reference sums."""
    a, b = sums(ref, n), sums(res, n)
    keys = ("N_gamma", "N_neutron", "E")
    ws = np.array([w[k] for k in keys])

    def L(idx):
        r = np.array([b[k][idx].sum() / a[k].sum() for k in keys])
        return np.log((ws * r).sum() / ws.sum())
    all_idx = np.arange(n)
    rng = np.random.default_rng(seed)
    boot = [L(rng.integers(0, n, n)) for _ in range(n_boot)]
    ratios = {k: float(b[k].sum() / a[k].sum()) for k in keys}
    return float(L(all_idx)), float(np.var(boot)), ratios


# ---------------------------------------------------------------- GP
SQUASH = 0.5


def squash(y):
    """Soft clip for the GP only: ~identity for |y| << SQUASH (the region the
    optimum lives in), saturating for the cliff values (x2-x10 worse shapes)
    so that a stationary kernel is not dragged around by them."""
    return SQUASH * np.tanh(np.asarray(y) / SQUASH)


def fit_gp(X, y, noise):
    """GP on squashed losses (see squash); predictions are in squashed units,
    identical to the loss near the optimum."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    y = squash(y)
    ys = y.std() or 1.0
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(DIM, 0.3),
                                                  length_scale_bounds=(0.03, 20.0), nu=2.5)
    gp = GaussianProcessRegressor(kernel=k, alpha=np.maximum(noise, 1e-6) / ys ** 2,
                                  normalize_y=True, n_restarts_optimizer=8, random_state=0)
    gp.fit(X, y)
    return gp


def propose(gp, X, y, q, rng, n_sobol=2048, n_local=512):
    cand = qmc.Sobol(DIM, scramble=True, seed=int(rng.integers(1 << 30))).random(n_sobol)
    best = X[np.argsort(gp.predict(X))[:4]]
    local = best[rng.integers(0, len(best), n_local)] + rng.normal(0, 0.06, (n_local, DIM))
    cand = np.clip(np.vstack([cand, local]), 0, 1)
    draws = gp.sample_y(cand, n_samples=q, random_state=int(rng.integers(1 << 30)))
    picks = []
    for j in range(q):
        order = np.argsort(draws[:, j])
        for i in order:   # distinct candidates within a batch
            if all(np.linalg.norm(cand[i] - cand[p]) > 1e-3 for p in picks):
                picks.append(i)
                break
    return cand[picks]


# ---------------------------------------------------------------- driver
def _load():
    f = BO / "evals.json"
    return json.loads(f.read_text()) if f.exists() else []


def _save(evals):
    BO.mkdir(parents=True, exist_ok=True)
    (BO / "evals.json").write_text(json.dumps(evals, indent=1))


def weights(a):
    return {"N_gamma": a.w_gamma, "N_neutron": a.w_neutron, "E": a.w_energy}


def loss_of(e, w):
    """Loss of a stored evaluation under weights w (from its stored ratios)."""
    keys = ("N_gamma", "N_neutron", "E")
    ws = np.array([w[k] for k in keys])
    r = np.array([e["ratios"][k] for k in keys])
    return float(np.log((ws * r).sum() / ws.sum()))


def xy(evals, w, noise_sd):
    """Design matrix, losses and GP noise variances under weights w.

    noise_sd > 0: a fixed per-point noise -- the seed-to-seed reproducibility.
    With common random numbers the event-sampling part of the bootstrap
    variance is shared by all candidates, so it shifts the whole landscape
    together and is not noise for the comparison. noise_sd = 0: use each
    point's own bootstrap variance (stored, for the default weights)."""
    X = np.array([e["u"] for e in evals])
    y = np.array([loss_of(e, w) for e in evals])
    s2 = (np.full(len(y), noise_sd ** 2) if noise_sd > 0
          else np.array([e["var"] for e in evals]))
    return X, y, s2


def run(a):
    w = weights(a)
    n = a.events or None
    fixed = np.load(staged.STAGEA / "fixed.npz")
    n_ev = n or int(fixed["n_events"])
    ref_tip = shape.Tip()
    ref = staged.evaluate_tip(ref_tip, BO / "ref_k4geo", n, n_chunks=4, jobs=4)
    staged.split_tipzone(1, n)          # the candidates' input, written once, before any thread
    evals = _load()
    rng = np.random.default_rng(a.seed + len(evals))

    def do(u, tag):
        tip = to_tip(u)
        t0 = time.time()
        res = staged.evaluate_tip(tip, BO / tag, n, n_chunks=1, jobs=1)
        L, var, ratios = loss(res, ref, n_ev, w)
        return {"tag": tag, "u": list(map(float, u)), "tip": tip.to_dict(), "loss": L,
                "var": var, "ratios": ratios, "seconds": time.time() - t0}

    if not evals:
        k4 = to_unit(ref_tip)
        init = qmc.Sobol(DIM, scramble=True, seed=a.seed).random(a.n_init - 1)
        batch = [k4] + list(init)
        for b0 in range(0, len(batch), a.q):
            part = batch[b0:b0 + a.q]
            with ThreadPoolExecutor(a.q) as pool:
                evals += list(pool.map(lambda iu: do(iu[1], f"e{len(evals) + iu[0]:03d}"),
                                       enumerate(part)))
            _save(evals)
            print(f"init {len(evals)}: best L = {min(loss_of(e, w) for e in evals):+.3f}", flush=True)
    while len(evals) < a.budget:
        X, y, s2 = xy(evals, w, a.noise_sd)
        gp = fit_gp(X, y, s2)
        batch = propose(gp, X, y, a.q, rng)
        with ThreadPoolExecutor(a.q) as pool:
            new = list(pool.map(lambda iu: do(iu[1], f"e{len(evals) + iu[0]:03d}"),
                                enumerate(batch)))
        evals += new
        _save(evals)
        mu = gp.predict(X)
        ib = int(np.argmin(mu))
        print(f"{len(evals)} evals: batch L = {[round(loss_of(e, w), 3) for e in new]}, "
              f"surrogate best {evals[ib]['tag']} mu = {mu[ib]:+.3f}, "
              f"lengthscales {np.round(gp.kernel_.k2.length_scale, 2).tolist()}", flush=True)


def _jitter_unit(u, n, rng, dz_cm=1.0, dr_cm=0.05):
    """n perturbed copies of unit point u: tip start +- dz_cm, every radius
    +- dr_cm (Gaussian sigma), mapped back into the cube."""
    tip = to_tip(u)
    out = []
    for _ in range(n):
        v = tip.vector() + rng.normal(0, [dz_cm] + [dr_cm] * (DIM - 1))
        v[0] = np.clip(v[0], 4.0, 13.0)
        v[1] = np.clip(v[1], shape.R_FLOOR, shape.r_out(v[0]))
        for k, z in enumerate(shape.Z_CTRL):
            v[2 + k] = np.clip(v[2 + k], shape.R_FLOOR, _hi(z))
        out.append(to_unit(shape.Tip.from_vector(v)))
    return np.array(out)


def robust_minimum(gp, X, mu, n_cand=1500, n_jit=64, seed=3):
    """argmin over candidates of E[mu] under +-0.5 mm / +-1 cm jitter + 1 sd
    of the surrogate: a shape whose gain survives realistic tolerances."""
    rng = np.random.default_rng(seed)
    best = X[np.argsort(mu)[:6]]
    cand = np.vstack([qmc.Sobol(DIM, scramble=True, seed=seed).random(1024),
                      np.clip(best[rng.integers(0, len(best), n_cand)]
                              + rng.normal(0, 0.05, (n_cand, DIM)), 0, 1)])
    score = np.empty(len(cand))
    for i, u in enumerate(cand):
        J = _jitter_unit(u, n_jit, rng)
        m, s = gp.predict(J, return_std=True)
        score[i] = m.mean() + np.sqrt(m.var() + (s ** 2).mean())
    i = int(np.argmin(score))
    J = _jitter_unit(cand[i], 256, rng)
    m = gp.predict(J)
    return {"u": cand[i].tolist(), "score": float(score[i]),
            "mu": float(gp.predict(cand[i][None])[0]),
            "jittered_mean": float(m.mean()), "jittered_p90": float(np.quantile(m, 0.9)),
            "tip": to_tip(cand[i]).to_dict()}


def report(a):
    evals = _load()
    X, y, s2 = xy(evals, weights(a), a.noise_sd)
    gp = fit_gp(X, y, s2)
    mu, sd = gp.predict(X, return_std=True)
    order = np.argsort(mu)
    out = {"n_evals": len(evals),
           "kernel": str(gp.kernel_),
           "lengthscales": dict(zip(shape.NAMES, map(float, gp.kernel_.k2.length_scale))),
           "best_by_surrogate": [{"tag": evals[i]["tag"], "mu": float(mu[i]), "sd": float(sd[i]),
                                  "observed": float(y[i]), "ratios": evals[i]["ratios"],
                                  "tip": evals[i]["tip"]} for i in order[:5]]}
    # the surrogate's own minimum over the feasible cube
    cand = qmc.Sobol(DIM, scramble=True, seed=1).random(8192)
    cand = np.vstack([cand, np.clip(X[order[:4]][np.random.default_rng(1).integers(0, 4, 4096)]
                                    + np.random.default_rng(2).normal(0, 0.04, (4096, DIM)), 0, 1)])
    mc, sc = gp.predict(cand, return_std=True)
    i = int(np.argmin(mc))
    out["surrogate_minimum"] = {"u": cand[i].tolist(), "mu": float(mc[i]), "sd": float(sc[i]),
                                "tip": to_tip(cand[i]).to_dict()}
    out["robust_minimum"] = robust_minimum(gp, X, mu)
    (BO / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return gp, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--n-init", type=int, default=12)
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--events", type=int, default=0, help="0 = every source event")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--w-gamma", type=float, default=1.0)
    ap.add_argument("--w-neutron", type=float, default=1.0)
    ap.add_argument("--w-energy", type=float, default=0.0,
                    help="energy is heavy-tailed (one escaping particle can carry 10 %% of a "
                         "sample): off by default, reported and validated separately")
    ap.add_argument("--noise-sd", type=float, default=0.03,
                    help="GP noise sd in L (seed reproducibility); 0 = per-point bootstrap")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)
