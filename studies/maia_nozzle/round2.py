"""Round 2 of the tip optimisation: a deeper tip zone and a wider bore range.

Round 1 (shape.py, bo.py) cut the nozzle at |z| = 1 m and kept k4geo's 3 mm
waist there; its optimum (e030) sat at the edges of that space (mouth, pocket
radius and pocket depth near their maxima). Round 2:

* the staging cut moves to |z| = 2 m. Between 1 and 2 m the k4geo borated
  liner and tungsten cladding stay where they are; only the bore is free;
* the bore has control points at z = 15, 30, 50, 75, 100, 102, 150, 200 cm
  (100/102 can make a step), plus the tip start and the mouth: 10 parameters;
* the bore may open to 20 mm radius (round 1: 15 mm), always leaving at
  least 3 mm of tungsten and never inside the beam stay-clear: the 3 mm
  k4geo aperture up to 1 m, the 5-sigma line beyond (nozzle.stay_clear).
  THE FIRST 28 EVALUATIONS (r000-r027) ONLY ENFORCED THE FLAT 3 mm, so most
  of the best of them cut into the beam (r016 at 3.1 sigma, r019 at 2.5).
  They stay in the surrogate as training data (the physics is right) but
  `feasible` keeps them out of the report and of every new proposal;
* the loss is detector occupancy (occupancy.py): the mean of prompt
  tracker hits per layer and prompt photons into the ECAL, each relative to
  k4geo -- the 5 T reach and the silicon threshold included;
* the search is seeded with k4geo, e030 and round 1's robust optimum, which
  are all points of this space.

    python3 round2.py stageA            # once, ~40 min
    python3 round2.py run --budget 28   # batches of 4, 1000 decays each
    python3 round2.py report

Round 3 (`--round 3` after any command) is the same search with the real
upstream tungsten (ir_source.py) and MAIA's solenoid field, on all its events.
It starts afresh from k4geo, e030, the robust optimum and the five best shapes
of round 2, their bores opened to the 5-sigma stay-clear where they cut it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bo  # noqa: E402  (squash, Thompson sampling helpers)
import evaluate as ev  # noqa: E402
import nozzle as nzm  # noqa: E402
import shape  # noqa: E402
import staged  # noqa: E402
from hepmc_io import read_events, write_events  # noqa: E402

WORK = HERE / "work"
STAGEA = WORK / "stageA2"
R2 = WORK / "round2"
SRC = WORK / "source"
CHUNKS = WORK / "chunks_all"
ROUND = 2
Z_CUT = 200.0
Z_CTRL = (15.0, 30.0, 50.0, 75.0, 100.0, 102.0, 150.0, 200.0)
NAMES = ("z_tip", "r_mouth") + tuple(f"r{z:g}" for z in Z_CTRL)
DIM = len(NAMES)
R_FLOOR, R_CAP, WALL = 0.3, 2.0, 0.3
K4 = nzm.Nozzle()


def material_r(z):
    """Outer radius of the tungsten the bore cuts into at z: the 10-degree
    cone up to 1 m, the k4geo core (inside the liner) beyond."""
    return shape.r_out(z) if z <= 100.0 else K4.core_out(z)


@dataclass
class Tip2:
    z_tip: float
    r_mouth: float
    radii: tuple    # bore at Z_CTRL

    def bore(self):
        return [(self.z_tip, self.r_mouth)] + list(zip(Z_CTRL, self.radii))

    def violations(self):
        out = []
        if not 4.0 <= self.z_tip <= 13.0:
            out.append("z_tip")
        if not R_FLOOR <= self.r_mouth <= shape.r_out(self.z_tip) + 1e-9:
            out.append("mouth")
        for z, r in zip(Z_CTRL, self.radii):
            if not nzm.stay_clear(z) - 1e-9 <= r <= min(material_r(z) - WALL, R_CAP) + 1e-9:
                out.append(f"bore at {z}")
        return out

    def core_planes(self):
        """W core of the tip zone: outer = 10-deg cone to 1 m, then the k4geo
        core radius (13.47 cm) to 2 m."""
        pts = self.bore()
        planes = []
        for z, r in pts:
            if z <= 100.0:
                planes.append((z, r, shape.r_out(z)))
            if z == 100.0:
                planes.append((z, r, K4.core_out(100.0 + 1e-9)))
            if z > 100.0:
                planes.append((z, r, K4.core_out(z)))
        return planes

    def to_dict(self):
        return {"z_tip": self.z_tip, "r_mouth": self.r_mouth,
                **{f"r{z:g}": r for z, r in zip(Z_CTRL, self.radii)}}

    def vector(self):
        return np.array([self.z_tip, self.r_mouth, *self.radii])


def from_round1(t: shape.Tip) -> Tip2:
    """A round-1 tip as a round-2 point: beyond 1 m it had the k4geo waist
    (3 mm at 1 m, the 5-sigma line after), so r102/r150/r200 follow k4geo."""
    k4b = lambda z: K4.r_bore(z)
    return Tip2(t.z_tip, t.r_mouth,
                (t.r15, t.r30, t.r50, t.r75, t.r100, k4b(102.0), k4b(150.0), k4b(200.0)))


# ------------------------------------------------------------- unit cube
def _hi(z):
    return min(material_r(z) - WALL, R_CAP)


def u_min():
    """Smallest allowed point of the unit cube: the bore on the stay-clear.
    The cube itself still starts at R_FLOOR, so old evaluations keep their u."""
    return np.array([0.0, 0.0] + [(nzm.stay_clear(z) - R_FLOOR) / (_hi(z) - R_FLOOR)
                                  for z in Z_CTRL])


def feasible(u):
    return bool(np.all(np.asarray(u) >= u_min() - 1e-9))


def to_tip(u):
    u = np.clip(np.asarray(u, float), 0, 1)
    z_tip = 4.0 + 9.0 * u[0]
    mouth = R_FLOOR + u[1] * (shape.r_out(z_tip) - R_FLOOR)
    radii = tuple(R_FLOOR + uk * (_hi(z) - R_FLOOR) for uk, z in zip(u[2:], Z_CTRL))
    return Tip2(z_tip, mouth, radii)


def to_unit(t: Tip2):
    u = [(t.z_tip - 4.0) / 9.0, (t.r_mouth - R_FLOOR) / (shape.r_out(t.z_tip) - R_FLOOR)]
    u += [(r - R_FLOOR) / (_hi(z) - R_FLOOR) for r, z in zip(t.radii, Z_CTRL)]
    return np.clip(np.array(u), 0, 1)


# ------------------------------------------------------------- geometry
def _clip(planes, z0, z1):
    out = []
    for (za, a0, b0), (zb, a1, b1) in zip(planes, planes[1:]):
        for z in (z0, z1):
            if za < z < zb:
                f = (z - za) / (zb - za)
                out.append((z, a0 + f * (a1 - a0), b0 + f * (b1 - b0)))
        if z0 <= za <= z1:
            out.append((za, a0, b0))
    if z0 <= planes[-1][0] <= z1:
        out.append(planes[-1])
    out = sorted(out, key=lambda p: p[0])
    dedup = []
    for p in out:
        if dedup and abs(dedup[-1][0] - p[0]) < 1e-9 and abs(dedup[-1][1] - p[1]) < 1e-9 \
                and abs(dedup[-1][2] - p[2]) < 1e-9:
            continue
        dedup.append(p)
    return dedup


def blocks():
    """(name, material, planes): the fixed parts. Liner and cladding at
    1-2 m belong to the tip zone in stage B ('Mid*'), the rest beyond 2 m."""
    pcs = K4.polycones()
    core = pcs["NozzleW"][1]
    k = [i for i, p in enumerate(core) if abs(p[0] - 100.0) < 1e-9][-1]
    out = [("BlockW", "Tungsten_Alloy", _clip(core[k:], Z_CUT, 595.0))]
    for name, key in (("BCH", "NozzleBCH"), ("WCladding", "NozzleWCladding")):
        mat, planes = pcs[key]
        out.append((f"Mid{name}", mat, _clip(planes, 100.0, Z_CUT)))
        out.append((f"Block{name}", mat, _clip(planes, Z_CUT, 595.0)))
    return out


def tipzone_planes():
    zpi = shape.z_pipe_in(10.0)
    r1, r2 = shape.r_out(100.0), K4.r_out(Z_CUT)
    right = [(zpi, 0.0, nzm.BEAMPIPE_RIN_CM), (100.0, 0.0, r1), (Z_CUT, 0.0, r2)]
    return [(-z, a, b) for z, a, b in reversed(right)] + right


def gdml(tip: Tip2 | None) -> str:
    if hasattr(tip, "gdml"):              # a whole nozzle of its own (narrow.py)
        return tip.gdml()
    det, _ = nzm.detector_planes(K4)
    solids, vols, places = [], [], []

    def add(name, mat, planes, mirror):
        solids.append(nzm._polycone(name + "_s", planes, mirror))
        vols.append(f'    <volume name="{name}"><materialref ref="{mat}"/>'
                    f'<solidref ref="{name}_s"/></volume>')
        places.append(f'      <physvol name="{name}_pv"><volumeref ref="{name}"/></physvol>')

    for side, mirror in (("right", False), ("left", True)):
        for name, mat, planes in blocks():
            if name.startswith("Mid") and (tip is None or getattr(tip, "solid_mid", False)):
                continue          # stage A: the 1-2 m layers are inside TipZone
            add(f"{name}_{side}", mat, planes, mirror)
        if tip is not None:
            add(f"TipW_{side}", getattr(tip, "material", "Tungsten_Alloy"), tip.core_planes(), mirror)
            for name, mat, planes in getattr(tip, "extras", lambda: [])():      # linings (round4.py)
                add(f"{name}_{side}", mat, planes, mirror)
    if tip is None:
        add("TipZone", "Vacuum", tipzone_planes(), False)
    add("Detector", "Vacuum", det, False)
    zpi = shape.z_pipe_in(10.0)
    solids.append(f'    <tube name="BeamPipe_s" rmin="{nzm.BEAMPIPE_RIN_CM}" '
                  f'rmax="{nzm.BEAMPIPE_ROUT_CM}" z="{2 * (zpi - nzm.EPS):.6f}" '
                  f'deltaphi="360" aunit="deg" lunit="cm"/>')
    vols.append('    <volume name="BeamPipe"><materialref ref="Beryllium"/>'
                '<solidref ref="BeamPipe_s"/></volume>')
    places.append('      <physvol name="BeamPipe_pv"><volumeref ref="BeamPipe"/></physvol>')
    if getattr(tip, "pipe_cone", 0):          # a trimmed tip: Be from the pipe's end to the lip
        z1, t = tip.points[0][0] - nzm.EPS, tip.pipe_cone
        cone = [(z, shape.r_out(z) - t - nzm.EPS, shape.r_out(z) - nzm.EPS) for z in (zpi + nzm.EPS, z1)]
        for side, mirror in (("right", False), ("left", True)):
            add(f"PipeCone_{side}", "Beryllium", cone, mirror)
    solids.append('    <box name="World_s" x="1400" y="1400" z="1490" lunit="cm"/>')
    world = ('    <volume name="World"><materialref ref="Vacuum"/><solidref ref="World_s"/>\n'
             + "\n".join(places) + "\n    </volume>")
    label = "round-2 stage A" if tip is None else f"round-2 tip {tip.to_dict()}"
    return (f'<?xml version="1.0"?>\n<!-- MAIA nozzle, {label}; studies/maia_nozzle/round2.py -->\n'
            "<gdml>\n" + nzm.MATERIALS + "  <solids>\n" + "\n".join(solids)
            + "\n  </solids>\n  <structure>\n" + "\n".join(vols) + "\n" + world
            + "\n  </structure>\n  <setup name=\"Default\" version=\"1.0\">\n"
              "    <world ref=\"World\"/>\n  </setup>\n</gdml>\n")


# ------------------------------------------------------------- stages
def stage_a(jobs=4, seed=7):
    chunks, _, _ = ev.split_source(SRC / "source.hepmc", jobs, CHUNKS, None)
    gd = gdml(None)
    tasks = []
    for k, (chunk, first, n) in enumerate(chunks):
        d = STAGEA / f"c{k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stageA.gdml").write_text(gd)
        if not (d / chunk.name).exists():
            os.link(chunk, d / chunk.name)
        (d / "first").write_text(str(first))
        tasks.append((d, staged._cfg("stageA.gdml", chunk.name, n, seed + k, ["TipZone", "Detector"])))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda t: staged._gdmltp(t[1], t[0]), tasks))
    # reuse staged.collect_stage_a with its STAGEA pointed here
    old = staged.STAGEA
    staged.STAGEA = STAGEA
    try:
        staged.collect_stage_a()
    finally:
        staged.STAGEA = old


def use_round3():
    global ROUND, SRC, CHUNKS, STAGEA, R2, N_SUB
    ROUND, N_SUB = 3, None
    SRC, CHUNKS = WORK / "source_ir", WORK / "chunks_ir"
    STAGEA, R2 = WORK / "stageA3", WORK / "round3"


N_SUB = 1000   # decays per optimiser evaluation (same subset for every candidate: CRN)


def evaluate_tip(tip: Tip2, workdir, n_chunks=1, jobs=1, seed=7):
    """Stage B through staged.evaluate_tip's machinery, pointed at round 2."""
    old_a, old_gdml = staged.STAGEA, staged.shape.gdml
    staged.STAGEA = STAGEA
    staged.shape.gdml = lambda t, **kw: gdml(t)
    try:
        return staged.evaluate_tip(tip, workdir, N_SUB, n_chunks=n_chunks, jobs=jobs, seed=seed)
    finally:
        staged.STAGEA, staged.shape.gdml = old_a, old_gdml


# ------------------------------------------------------------- optimiser
def fit_gp(X, y, noise):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
    y = bo.squash(y)
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(DIM, 0.3),
                                                  length_scale_bounds=(0.03, 20.0), nu=2.5)
    gp = GaussianProcessRegressor(kernel=k, alpha=np.maximum(noise, 1e-6) / (y.std() or 1) ** 2,
                                  normalize_y=True, n_restarts_optimizer=8, random_state=0)
    return gp.fit(X, y)


def propose(gp, X, q, rng):
    lo = u_min()
    cand = qmc.Sobol(DIM, scramble=True, seed=int(rng.integers(1 << 30))).random(2048)
    cand = lo + cand * (1 - lo)
    Xf = np.maximum(X, lo)          # an evaluation inside the beam -> its nearest legal bore
    best = Xf[np.argsort(gp.predict(Xf))[:4]]
    local = np.clip(best[rng.integers(0, len(best), 1024)] + rng.normal(0, 0.06, (1024, DIM)), lo, 1)
    cand = np.vstack([cand, local])
    draws = gp.sample_y(cand, n_samples=q, random_state=int(rng.integers(1 << 30)))
    picks = []
    for j in range(q):
        for i in np.argsort(draws[:, j]):
            if all(np.linalg.norm(cand[i] - cand[p]) > 1e-3 for p in picks):
                picks.append(i)
                break
    return cand[picks]


def _evals():
    f = R2 / "evals.json"
    return json.loads(f.read_text()) if f.exists() else []


def _save(e):
    R2.mkdir(parents=True, exist_ok=True)
    (R2 / "evals.json").write_text(json.dumps(e, indent=1))


_TBX = None


def loss(res, ref, n, noise_sd=0.03):
    """Occupancy loss: L = log(mean(tracker hits, ECAL photons)), each
    relative to k4geo, prompt only (occupancy.py); counts reported too."""
    import occupancy as occ
    global _TBX
    if _TBX is None:
        _TBX = occ.bunch_times(SRC / "source.hepmc")
    a = ev.per_event(ref, n)
    b = ev.per_event(res, n)
    ratios = {k: float(b[k].sum() / a[k].sum()) for k in ("N", "N_gamma", "N_neutron", "E")}
    oa, ob = occ.per_event(ref, _TBX, n), occ.per_event(res, _TBX, n)
    for k in ("trk_total", "trk_charged", "trk_photon", "ecal_n", "ecal_E", "prompt_n"):
        ratios[k] = float(ob[k].sum() / oa[k].sum())
    L = math.log(0.5 * (ratios["trk_total"] + ratios["ecal_n"]))
    if ROUND == 3:      # paired bootstrap over decays
        i = np.random.default_rng(5).integers(0, n, (300, n))
        m = 0.5 * sum(ob[k][i].sum(1) / oa[k][i].sum(1) for k in ("trk_total", "ecal_n"))
        noise_sd = max(noise_sd, float(np.std(np.log(np.maximum(m, 1e-9)))))
    return float(L), noise_sd ** 2, ratios


def run(budget=28, q=4, seed=2027):
    fixed = np.load(STAGEA / "fixed.npz")
    n = min(N_SUB or 10 ** 9, int(fixed["n_events"]))
    old = staged.STAGEA
    staged.STAGEA = STAGEA
    try:
        staged.split_tipzone(1, N_SUB)
        staged.split_tipzone(4, N_SUB)
    finally:
        staged.STAGEA = old
    ref = evaluate_tip(from_round1(shape.Tip()), R2 / "ref_k4geo", n_chunks=4, jobs=4)
    evals = _evals()
    rng = np.random.default_rng(seed + len(evals))

    def do(u, tag):
        tip = to_tip(u)
        t0 = time.time()
        res = evaluate_tip(tip, R2 / tag)
        L, var, ratios = loss(res, ref, n)
        return {"tag": tag, "u": list(map(float, u)), "tip": tip.to_dict(), "loss": L, "var": var,
                "ratios": ratios, "seconds": time.time() - t0}

    def batch(us):
        nonlocal evals
        start = len(evals)
        with ThreadPoolExecutor(q) as pool:
            evals += list(pool.map(lambda iu: do(iu[1], f"r{start + iu[0]:03d}"), enumerate(us)))
        _save(evals)

    if len(evals) < 8:      # the seeded initial design; resumes mid-way
        r1 = json.loads((HERE / "results" / "bo_report.json").read_text())
        r1e = json.loads((HERE / "results" / "bo_evals.json").read_text())
        seeds = [from_round1(shape.Tip()),
                 from_round1(shape.Tip(**next(e for e in r1e if e["tag"] == "e030")["tip"])),
                 from_round1(shape.Tip(**r1["robust_minimum"]["tip"]))]
        old = json.loads((WORK / "round2" / "evals.json").read_text()) if ROUND == 3 else []
        old = [np.maximum(e["u"], u_min()) for e in sorted(old, key=lambda e: e["loss"])
               if e["tag"] not in ("r000", "r001", "r002")][:5]
        init = [to_unit(s) for s in seeds] + (old or list(qmc.Sobol(DIM, scramble=True, seed=seed).random(5)))
        for b0 in range(len(evals), len(init), q):
            batch(init[b0:b0 + q])
            print(f"init {len(evals)}: best L = {min(e['loss'] for e in evals):+.3f}", flush=True)
    while len(evals) < budget:
        X = np.array([e["u"] for e in evals])
        y = np.array([e["loss"] for e in evals])
        gp = fit_gp(X, y, np.array([e["var"] for e in evals]))
        batch(list(propose(gp, X, q, rng)))
        mu = gp.predict(X)
        print(f"{len(evals)} evals: batch {[round(e['loss'], 3) for e in evals[-q:]]}, "
              f"best legal {min(e['loss'] for e in evals if feasible(e['u'])):+.3f}", flush=True)


def report():
    evals = _evals()
    X = np.array([e["u"] for e in evals])
    y = np.array([e["loss"] for e in evals])
    gp = fit_gp(X, y, np.array([e["var"] for e in evals]))
    mu = gp.predict(X)
    order = np.argsort(mu)
    legal = [i for i in order if feasible(evals[i]["u"])]
    out = {"n_evals": len(evals), "n_legal": len(legal),
           "rejected_inside_beam": [evals[i]["tag"] for i in order if i not in legal],
           "lengthscales": dict(zip(NAMES, map(float, gp.kernel_.k2.length_scale))),
           "best": [{"tag": evals[i]["tag"], "mu": float(mu[i]), "observed": evals[i]["loss"],
                     "ratios": evals[i]["ratios"], "tip": evals[i]["tip"]} for i in legal[:6]]}
    (R2 / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stageA", "run", "report"])
    ap.add_argument("--budget", type=int, default=28)
    ap.add_argument("--round", type=int, default=2, choices=[2, 3])
    a = ap.parse_args()
    if a.round == 3:
        use_round3()
    {"stageA": stage_a, "run": lambda: run(a.budget), "report": report}[a.cmd]()
