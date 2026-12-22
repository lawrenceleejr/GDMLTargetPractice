"""Shadowed tip: keep the spray that crosses the IP off the thin tungsten.

Where the k4geo and e030 leakage comes from (real source, field on): 85% of
the prompt tracker hits and ECAL photons leave the DOWNSTREAM nozzle between
z = 6 and 30 cm, where a 10-degree cone is only a few cm thick. They are made
by the narrow fan of electrons and photons that passes the upstream nozzle's
waist, crosses the IP and strikes the bore of the opposite tip.

The fix is geometric. The bore has one beam-size aperture, the waist, at
z_w ~ 1 m. In front of it, on both sides of the IP, the bore stays just outside
the fan that the opposite waist lets through, so the first surface the fan
meets is the step at the far waist: behind ~17 cm of tungsten instead of 2-5,
and with its backscatter 2 z_w / c ~ 7 ns late in the detector.

    fan(z_w)   ray-traces every stage-A particle (field on) to get the envelope
    DESIGNS    shapes built on it, including narrower outer cones

    python3 shadow.py run NAME...       # stage B, one core per shape
    python3 shadow.py table             # results/shadow.json
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

import nozzle as nzm
import occupancy as occ
import round2 as r2
import shape

r2.use_round3()
RUNS = r2.WORK / "shadow"
K4 = nzm.Nozzle()
C = 299.792458          # mm/ns
WALL = 0.3              # cm


@dataclass
class Tip:
    """Any bore [(z, r)...] from the mouth to 2 m in an outer cone of `angle`."""
    points: list
    angle: float = 10.0
    label: str = ""
    solid_mid: bool = field(init=False)

    def __post_init__(self):
        self.solid_mid = self.angle != 10.0

    def bore(self):
        return self.points

    def outer(self, z):
        if self.angle == 10.0:
            return shape.r_out(z) if z <= 100.0 else K4.core_out(z)
        # projective cone, all tungsten up to where it meets the k4geo surface
        return min(math.tan(math.radians(self.angle)) * z, K4.r_out(z))

    def core_planes(self):
        zs = {z for z, _ in self.points} | {100.0}
        if self.solid_mid:
            zs |= {float(z) for z in range(100, 201, 5)}
        planes = []
        pts = list(self.points)
        for z in sorted(zs - {z for z, _ in pts}):
            pts.append((z, nzm._interp(self.points, z)))
        for z, r in sorted(pts, key=lambda p: p[0]):
            planes.append((z, r, self.outer(z)))
            if z == 100.0 and not self.solid_mid:
                planes.append((z, r, K4.core_out(100.0 + 1e-9)))
        return planes

    def check(self):
        for z in np.arange(self.points[0][0], 200.01, 0.5):
            r = nzm._interp(self.points, z)
            assert z < 15 or r >= nzm.stay_clear(z) - 1e-9, f"{self.label}: beam cut at {z}: {r}"
            assert self.outer(z) - r >= WALL - 1e-6, f"{self.label}: wall {self.outer(z) - r:.2f} cm at {z}"
        return self

    def to_dict(self):
        return {"points": self.points, "angle": self.angle, "label": self.label}


def back(z):
    """The waist and the stay-clear line behind it, to 2 m."""
    return [(z, nzm.stay_clear(z)), (200.0, nzm.stay_clear(200.0))]


W1 = [(10.0, 1.15), (100.9, 1.95)] + back(101.0)
W125 = [(15.0, 2.1), (124.9, 3.4)] + back(125.0)
DESIGNS = {
    # the bore on the fan, waist at 1 m / 1.25 m
    "shadow100": Tip(W1, label="shadowed, waist 1.0 m"),
    "shadow125": Tip(W125, label="shadowed, waist 1.25 m"),
    # the last 40 cm before the step widened: backscatter meets a wall, not the mouth
    "trap100": Tip([(10.0, 1.15), (60.0, 1.65), (60.1, 4.0), (100.9, 4.0)] + back(101.0),
                   label="shadowed + trap, waist 1.0 m"),
    # the same bore in narrower cones
    "shadow100_8": Tip([(12.0, 1.17), (100.9, 1.95)] + back(101.0), 8.0, "shadowed, 8 deg"),
    "trap100_8": Tip([(12.0, 1.17), (60.0, 1.65), (60.1, 4.0), (100.9, 4.0)] + back(101.0), 8.0,
                     "shadowed + trap, 8 deg"),
    "shadow100_7": Tip([(13.0, 1.18), (100.9, 1.95)] + back(101.0), 7.0, "shadowed, 7 deg"),
    "shadow100_6": Tip([(15.0, 1.2), (100.9, 1.95)] + back(101.0), 6.0, "shadowed, 6 deg"),
}


def run(names):
    for n in names:
        DESIGNS[n].check()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: r2.evaluate_tip(DESIGNS[n], RUNS / n), names))


# ------------------------------------------------------------------- scoring
def ecal_lateness(rec, tb):
    """Per crossing: arrival at the ECAL minus light from the IP to the same
    point [ns]; nan if not a photon above threshold that reaches it."""
    out = np.full(len(rec["cx_ke"]), np.nan)
    k = np.where((np.abs(rec["cx_pdg"]) == 22) & (rec["cx_ke"] > occ.ECAL_MIN))[0]
    s = np.linspace(0, 6000, 1200)
    for a in range(0, len(k), 5000):
        b = k[a:a + 5000]
        p = np.stack([rec[f"cx_p{c}"][b] for c in "xyz"])
        u = p / np.linalg.norm(p, axis=0)
        X, Y, Z = (rec[f"cx_{c}"][b, None] + u[i][:, None] * s for i, c in enumerate("xyz"))
        R, Z = np.hypot(X, Y), np.abs(Z)
        ins = ((R >= 1857) & (R <= 2124.5) & (Z <= 2307)) | \
              ((R >= 310) & (R <= 2124.5) & (Z >= 2307) & (Z <= 2574.5))
        j = ins.argmax(1)
        D = np.hypot(R, Z)[np.arange(len(b)), j]
        t = rec["cx_t"][b] - tb[rec["cx_event"][b].astype(int)] + s[j] / C - D / C
        out[b] = np.where(ins.any(1), t, np.nan)
    return out


def score(rec, tb, n):
    pe = occ.per_event(rec, tb, n)
    late = ecal_lateness(rec, tb)
    e = rec["cx_event"].astype(int)
    ok = (late > -0.2) & (late < 0.3)
    pe["ecal_n_intime"] = np.bincount(e[ok], minlength=n).astype(float)
    pe["ecal_E_intime"] = np.bincount(e[ok], rec["cx_ke"][ok], minlength=n)
    return pe


def table():
    n = int(np.load(r2.STAGEA / "fixed.npz")["n_events"])
    tb = occ.bunch_times(r2.SRC / "source.hepmc")
    load = lambda d: dict(np.load(d / "result.npz", allow_pickle=True))
    runs = {"k4geo": r2.R2 / "ref_k4geo"}
    runs.update({k: RUNS / k for k in DESIGNS})
    runs = {k: d for k, d in runs.items() if (d / "result.npz").exists()}
    pe = {k: score(load(d), tb, n) for k, d in runs.items()}
    ref = pe["k4geo"]
    keys = ("trk_total", "ecal_n", "ecal_E", "ecal_n_intime", "all_n")
    boot = np.random.default_rng(3).integers(0, n, (400, n))
    out = {}
    print(f"{'design':14s}{'eta':>6s}" + "".join(f"{k:>18s}" for k in keys) + "   hits")
    for name, p in pe.items():
        t = DESIGNS.get(name)
        a = 10.0 if t is None else t.angle
        row = {k: (float(p[k].sum() / ref[k].sum()),
                   float((p[k][boot].sum(1) / ref[k][boot].sum(1)).std())) for k in keys}
        out[name] = {"eta": -math.log(math.tan(math.radians(a) / 2)), "ratios": row,
                     "counts": {k: float(p[k].sum()) for k in keys}}
        print(f"{name:14s}{out[name]['eta']:6.2f}"
              + "".join(f"{v[0]:10.3f}+-{v[1]:.3f} " for v in row.values())
              + f"  {p['trk_total'].sum():.0f}/{p['ecal_n'].sum():.0f}")
    (r2.HERE / "results" / "shadow.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    run(sys.argv[2:]) if sys.argv[1] == "run" else table()
