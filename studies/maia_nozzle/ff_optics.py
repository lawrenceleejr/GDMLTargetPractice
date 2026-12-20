"""A matched final-focus triplet for the 5 TeV beam, and the decay electrons it
produces.

There is no public field map of the 10 TeV muon-collider final focus, so the
source of this study is a *model* with the published baseline numbers
(IMCC, arXiv:2504.21417): L* = 6 m, beta* = 1.5 mm, a quadrupole triplet with
no dipole component, <= 20 T at the coil aperture. The triplet gradients are
solved here so that a beam with beta* = 1.5 mm, alpha* = 0 at the IP comes out
of the triplet parallel (alpha_x = alpha_y = 0) in both planes -- the textbook
final-focus condition -- and the apertures are sized at 5 sigma_max + 1 cm.

Decays are uniform in path length (gamma c tau = 31 168 km at 5 TeV), the muon
at the decay point is drawn from the local Twiss ellipse, and the electron from
an exact unpolarised Michel decay boosted to the lab, so its energy and angle to
the muon are correlated as they should be.

Conventions: s = distance UPSTREAM of the IP (m); the incoming mu- beam moves
along +z with z = -s. A G4QuadrupoleMagField of gradient G (B = (G y, G x, 0))
gives an incoming negative particle k_x = -G/(B rho), k_y = +G/(B rho).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

C = 0.299792458            # GeV per (T m)
M_MU = 0.1056583755        # GeV
E_MU = 5000.0              # GeV, beam energy
GAMMA = E_MU / M_MU
BRHO_MU = E_MU / C         # T m
EPS_N = 25e-6              # m rad, normalised emittance
EPS = EPS_N / GAMMA        # geometric
BETA_STAR = 1.5e-3         # m
L_STAR = 6.0               # m
CTAU_MU = 658.6384         # m
N_MU_BUNCH = 1.8e12        # muons per bunch (IMCC 10 TeV)


@dataclass
class Quad:
    name: str
    s0: float           # start (closest to IP), m
    length: float       # m
    gradient: float     # T/m, G4QuadrupoleMagField convention
    aperture: float = 0.0   # m, radius of the field region / liner bore

    @property
    def s1(self):
        return self.s0 + self.length


def _quad_matrix(k, L):
    if abs(k) < 1e-15:
        return np.array([[1.0, L], [0.0, 1.0]])
    if k > 0:
        r = math.sqrt(k)
        return np.array([[math.cos(r * L), math.sin(r * L) / r],
                         [-r * math.sin(r * L), math.cos(r * L)]])
    r = math.sqrt(-k)
    return np.array([[math.cosh(r * L), math.sinh(r * L) / r],
                     [r * math.sinh(r * L), math.cosh(r * L)]])


def _twiss_step(tw, M):
    """Propagate (beta, alpha, gamma) through a 2x2 transfer matrix."""
    b, a, g = tw
    (m11, m12), (m21, m22) = M
    return (m11 * m11 * b - 2 * m11 * m12 * a + m12 * m12 * g,
            -m11 * m21 * b + (m11 * m22 + m12 * m21) * a - m12 * m22 * g,
            m21 * m21 * b - 2 * m21 * m22 * a + m22 * m22 * g)


@dataclass
class FinalFocus:
    """Triplet Q1 (nearest the IP), Q2, Q3; Q1 and Q3 share one gradient."""
    l1: float = 4.0
    l2: float = 6.0
    l3: float = 4.0
    gap: float = 0.75
    g1: float = 0.0
    g2: float = 0.0
    quads: list = field(default_factory=list)

    def build(self):
        s = L_STAR
        self.quads = []
        for name, L, g in (("Q1", self.l1, self.g1), ("Q2", self.l2, self.g2),
                           ("Q3", self.l3, self.g1)):
            self.quads.append(Quad(name, s, L, g))
            s += L + self.gap
        return self

    @property
    def s_end(self):
        return self.quads[-1].s1

    def k_at(self, s, plane):
        """Focusing strength felt by the incoming mu- at s, 1/m^2."""
        for q in self.quads:
            if q.s0 <= s < q.s1:
                k = q.gradient / BRHO_MU
                return -k if plane == "x" else k
        return 0.0

    def twiss(self, s, plane):
        """(beta, alpha_in) at s for the INCOMING beam (alpha w.r.t. z)."""
        tw = (BETA_STAR, 0.0, 1.0 / BETA_STAR)
        edges = sorted({0.0, s, *[q.s0 for q in self.quads], *[q.s1 for q in self.quads]})
        pos = 0.0
        for e in edges:
            if e <= pos:
                continue
            if e > s:
                break
            mid = 0.5 * (pos + e)
            tw = _twiss_step(tw, _quad_matrix(self.k_at(mid, plane), e - pos))
            pos = e
        if pos < s:
            tw = _twiss_step(tw, _quad_matrix(self.k_at(0.5 * (pos + s), plane), s - pos))
        # tw is in the outgoing (s) frame; the incoming beam's alpha w.r.t. z
        # = -s has the opposite sign.
        return tw[0], -tw[1]

    def solve(self):
        """Gradients for alpha_x = alpha_y = 0 at the far end of Q3."""
        from scipy.optimize import fsolve

        def f(g):
            self.g1, self.g2 = g
            self.build()
            return [self.twiss(self.s_end, "x")[1], self.twiss(self.s_end, "y")[1]]

        best = None
        for g0 in ([150.0, -150.0], [-150.0, 150.0], [250.0, -200.0], [-250.0, 200.0],
                   [100.0, -100.0], [-100.0, 100.0]):
            sol, info, ier, _ = fsolve(f, g0, full_output=True)
            if ier == 1 and max(abs(np.array(f(sol)))) < 1e-8:
                peak = max(abs(sol))
                if best is None or peak < best[0]:
                    best = (peak, sol)
        if best is None:
            raise RuntimeError("triplet matching failed")
        self.g1, self.g2 = best[1]
        self.build()
        # apertures: 5 sigma_max (both planes) + 1 cm for the shielding liner
        for q in self.quads:
            ss = np.linspace(q.s0, q.s1, 50)
            bmax = max(max(self.twiss(x, "x")[0], self.twiss(x, "y")[0]) for x in ss)
            q.aperture = 5.0 * math.sqrt(EPS * bmax) + 0.01
        return self

    def summary(self):
        rows = []
        for q in self.quads:
            rows.append(f"{q.name}: s = {q.s0:5.2f}-{q.s1:5.2f} m, G = {q.gradient:+7.1f} T/m, "
                        f"aperture r = {100 * q.aperture:4.1f} cm, "
                        f"pole-tip field {abs(q.gradient) * q.aperture:4.1f} T")
        return "\n".join(rows)


# ------------------------------------------------------------- decay sampling
def michel_x(n, rng):
    """Rest-frame e- energy fraction x = 2E*/m_mu, pdf 2x^2(3-2x) (unpolarised)."""
    out = np.empty(n)
    filled = 0
    while filled < n:
        x = rng.random(2 * (n - filled))
        u = rng.random(2 * (n - filled)) * 2.0      # pdf max = 2 at x = 1
        ok = x[u < 2 * x * x * (3 - 2 * x)]
        take = min(len(ok), n - filled)
        out[filled:filled + take] = ok[:take]
        filled += take
    return out


def decay_electrons(ff: FinalFocus, n, s_min, s_max, rng):
    """n decay electrons from mu- decays uniform in s in [s_min, s_max] (m).

    Returns a dict of numpy arrays: s, x, y, z (mm), px, py, pz, E (GeV).
    """
    s = rng.uniform(s_min, s_max, n)
    x = np.empty(n); xp = np.empty(n); y = np.empty(n); yp = np.empty(n)
    for i, si in enumerate(s):
        for plane, (pos, ang) in (("x", (x, xp)), ("y", (y, yp))):
            b, a = ff.twiss(si, plane)
            g = (1 + a * a) / b
            cov = EPS * np.array([[b, -a], [-a, g]])
            pos[i], ang[i] = rng.multivariate_normal([0.0, 0.0], cov)
    # muon direction (unit), then the Michel electron boosted along it
    mu_dir = np.stack([xp, yp, np.ones(n)], axis=1)
    mu_dir /= np.linalg.norm(mu_dir, axis=1)[:, None]
    xr = michel_x(n, rng)
    e_star = 0.5 * M_MU * xr                       # massless e-
    cth = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2 * math.pi, n)
    sth = np.sqrt(1 - cth * cth)
    beta = math.sqrt(1 - 1 / GAMMA ** 2)
    e_lab = GAMMA * e_star * (1 + beta * cth)
    p_par = GAMMA * e_star * (cth + beta)
    p_perp = e_star * sth
    # build a frame around mu_dir
    a = np.where(np.abs(mu_dir[:, 0:1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u1 = np.cross(mu_dir, a); u1 /= np.linalg.norm(u1, axis=1)[:, None]
    u2 = np.cross(mu_dir, u1)
    p = (p_par[:, None] * mu_dir
         + (p_perp * np.cos(phi))[:, None] * u1 + (p_perp * np.sin(phi))[:, None] * u2)
    return {"s": s, "x": 1e3 * x, "y": 1e3 * y, "z": -1e3 * s,
            "px": p[:, 0], "py": p[:, 1], "pz": p[:, 2], "E": e_lab}


def decays_per_bunch_per_m():
    return N_MU_BUNCH / (GAMMA * CTAU_MU)


def write_hepmc(path, ev, first_event=0):
    """One HepMC3 event per decay: the e- (status 1) from a mu- (status 4)
    vertex at the decay point. Units GeV, mm."""
    m_e = 0.51099895e-3
    with open(path, "w") as f:
        f.write("HepMC::Version 3.02.06\nHepMC::Asciiv3-START_EVENT_LISTING\n")
        for i in range(len(ev["E"])):
            px, py, pz, E = ev["px"][i], ev["py"][i], ev["pz"][i], ev["E"][i]
            pmag = math.sqrt(px * px + py * py + pz * pz)
            # put the electron on its mass shell (E stays, |p| rescaled)
            sc = math.sqrt(max(E * E - m_e * m_e, 0.0)) / pmag
            px, py, pz = px * sc, py * sc, pz * sc
            f.write(f"E {first_event + i} 1 2\nU GEV MM\n")
            f.write(f"P 1 0 13 0 0 {E_MU:.9e} {math.hypot(E_MU, M_MU):.9e} {M_MU:.9e} 4\n")
            f.write(f"V -1 0 [1] @ {ev['x'][i]:.9e} {ev['y'][i]:.9e} {ev['z'][i]:.9e} 0\n")
            f.write(f"P 2 -1 11 {px:.12e} {py:.12e} {pz:.12e} {E:.12e} {m_e:.9e} 1\n")
        f.write("HepMC::Asciiv3-END_EVENT_LISTING\n")


if __name__ == "__main__":
    ff = FinalFocus().solve()
    print(ff.summary())
    for s in (0.0, 1.0, 6.0, ff.quads[0].s1, ff.quads[1].s1, ff.s_end):
        bx, ax = ff.twiss(s, "x"); by, ay = ff.twiss(s, "y")
        print(f"s={s:6.2f} m  beta_x={bx:9.1f} alpha_x={ax:8.2f}  beta_y={by:9.1f} "
              f"alpha_y={ay:8.2f}  sigma_max={1e3 * math.sqrt(EPS * max(bx, by)):.2f} mm")
    print(f"decays per bunch per metre: {decays_per_bunch_per_m():.3g}")
