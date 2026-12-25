"""How narrow can the nozzle be before the detector is as full as with k4geo's 10 degrees?

The bore of 22c (or a variant), always in k4geo's machinable tungsten alloy, in a cone r = z tan(angle) that points at the
collision point, solid tungsten until the cone meets the k4geo surface; beyond
that point the k4geo layers. k4geo itself is 7.2 degrees wide at 2 m and 5.3 at
5.95 m, so below 7.2 degrees the nozzle beyond 2 m slims down as well. The beam
pipe runs on to where the cone is 2.3 cm wide; a 1 mm beryllium cone closes it
to the tip. A name with i after the tip's face (n10sy35i) has the pipe run straight into that face, no cone. The detector starts at the narrower surface.

Reference: always k4geo as it is, 10 degrees. MAIA's ECAL endcap starts at
r = 31 cm (7.65 degrees); 'wide' also counts an endcap that is extended down to the cone.

    python3 narrow.py list
    python3 narrow.py run std c8 c7 ...       # work/pool/<physics>/<name>
    python3 narrow.py table std               # results/narrow_<physics>.json
    python3 narrow.py export n6               # best/6deg/: GDML and all digits
    python3 narrow.py full c5                 # everything, no shortcuts: work/runs_ir_maps/<name>

Names: n5 = 22c's bore at 5 degrees with k4geo's polyethylene and cladding from 1 m on, scaled to the
cone; c5 = the same in solid tungsten (four times k4geo's neutrons, results/winner.json); k8 = k4geo's bore at 8; a suffix names a variant of VAR.
"""
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np

import nozzle as nzm
import occupancy as occ
import pool as P
import round2 as r2
import round4
import search
import waist

K4, EPS = nzm.Nozzle(), nzm.EPS
WALL, LIP = 0.3, 0.05                   # cm of tungsten in front of the pockets, and at the lip
eta = lambda deg: -math.log(math.tan(math.radians(deg) / 2))


def blocks_of(name):
    """22c's blocks [(z, r or None = the beam's clear line)...] and pocket radius; variants of them."""
    neck = [(44.162, 0.758), (61.577, 0.391)]
    ring = [(75.0, 0.4), (100.0, 0.3), (110.014, None)]
    r2_, r3 = [(139.39, None), (149.273, None)], [(172.1, None), (195.0, None)]
    v = {"": ([neck, ring, r2_, r3], 1.65, (44.062, 0.8)), "p": ([neck, ring, r2_, r3], 0.9, (44.062, 0.8)), **VAR}[name]
    return [(20.0, 3.4605), (23.0, 3.3805), v[2]], v[0], v[1]


def back(z0, l0, *rings, rp=1.65, rf=0.8, dr=0.367, rim=0.391):
    """The blocks further back, where a narrow cone is thicker: the neck from z0 over l0,
    narrowing to rim, then rings (z0, z1) on the beam's clear line."""
    out = [[(z0 + 0.1, rim + dr), (z0 + l0, max(rim, waist.sc(z0 + l0) + 0.02))]]
    for a, b in rings:
        r = [(a, 0.4 if a < 95 else None)] + ([(100.0, 0.3)] if a < 100 < b else []) + [(b, None)]
        out.append(r)
    return out, rp, (z0, rf)


VAR = {
    "a": back(60, 18, (92, 127), (150, 162), (178, 195)),               # everything 16 cm back
    "b": back(75, 20, (110, 145), (165, 195)),                          # 30 cm back, two rings
    "c": back(88, 22, (130, 165), (180, 195)),                          # stretched like the cone's thickness
    "ap": back(60, 18, (92, 127), (150, 162), (178, 195), rp=0.9),      # shallow pockets: thicker walls
    "bp": back(75, 20, (110, 145), (165, 195), rp=0.9),
    "bw": back(75, 20, (110, 145), (165, 195), rf=2.0),                 # a wide front
    "f": ([[(36.1, 0.758), (54.0, 0.391)], [(67.0, 0.4), (100.0, 0.3), (110.014, None)], *back(0, 1, (139.39, 149.273), (172.1, 195.0))[0][1:]], 1.65, (36.0, 0.8)),   # neck 8 cm forward
    "g": ([[(36.1, 0.758), (61.577, 0.391)], [(75.0, 0.4), (100.0, 0.3), (110.014, None)], *back(0, 1, (139.39, 149.273), (172.1, 195.0))[0][1:]], 1.65, (36.0, 0.8)),   # neck 8 cm longer
    "r": ([[(44.162, 0.70), (61.577, 0.34)], [(75.0, 0.36), (100.0, 0.3), (110.014, None)], *back(0, 1, (139.39, 149.273), (172.1, 195.0))[0][1:]], 1.65, (44.062, 0.74)),  # tighter rim
    "z": ([[(44.162, 0.758), (61.577, 0.391), (70.0, 0.39)], [(78.0, 0.4), (100.0, 0.3), (110.014, None)], *back(0, 1, (139.39, 149.273), (172.1, 195.0))[0][1:]], 1.65, (44.062, 0.8)),  # neck runs on to 70 cm
    "u": ([[(44.162, 0.758), (61.577, 0.391), (75.0, 0.4), (100.0, 0.3), *((z, None) for z in (110.014, 139.39, 149.273, 172.1, 195.0, 200.0))]], 1.65, (44.062, 0.8)),   # no pockets: filled flush with the rings
    "s": ([[(61.6, 0.39), (74.5, 0.39), (100.0, 0.3), (200.0, None)]], 1.65, (44.1, 0.76)),   # plain: funnel, neck, then k4geo's hole
    "sv": ([[(80.0, 0.3706), (100.0, 0.3), (200.0, None)]], 1.65, (60.0, 0.76)),              # the same, funnel and neck 16 to 18 cm back
    "sw": ([[(95.0, 0.3176), (100.0, 0.3), (200.0, None)]], 1.65, (75.0, 0.76)),              # 31 to 33 cm back
    # the shallow pockets p one at a time, the others filled
    "p1": ([[(44.162, 0.758), (61.577, 0.391)], [(75.0, 0.4), (100.0, 0.3), *((z, None) for z in (110.014, 139.39, 149.273, 172.1, 195.0, 200.0))]], 0.9, (44.062, 0.8)),
    "p2": ([[(44.162, 0.758), (61.577, 0.391), (75.0, 0.4), (100.0, 0.3), (110.014, None)], [(z, None) for z in (139.39, 149.273, 172.1, 195.0, 200.0)]], 0.9, (44.062, 0.8)),
    "p3": ([[(44.162, 0.758), (61.577, 0.391), (75.0, 0.4), (100.0, 0.3), *((z, None) for z in (110.014, 139.39, 149.273))], [(z, None) for z in (172.1, 195.0, 200.0)]], 0.9, (44.062, 0.8)),
    "o": ([[(100.0, 0.3), (135.0, None)], [(155.0, None), (195.0, None)]], 1.65, (99.9, 0.8)),   # no neck, open to 1 m
}


K4BACK = [(100.0, 0.3), (200.0, waist.sc(200.0))]
WHOLE = {                                                     # k4geo's 10 degree nozzle with one change at a time
    "cut": [(24.281, K4.r_bore(24.281)), *K4BACK],                           # only shorter: starts at 24 cm
    "fun": [(24.281, 3.224), (44.062, K4.r_bore(44.062)), *K4BACK],          # and the funnel, no neck
}


def bore(name):
    front, bl, rp = blocks_of(name)
    p = list(front)
    for i, b in enumerate(bl):
        b = [(z, waist.sc(z) if r is None else r) for z, r in b]
        if i:
            p += [(p[-1][0] + 0.1, rp), (b[0][0] - 0.1, rp)]
        p += b
    return p + ([(p[-1][0] + 0.1, rp), (200.0, rp)] if p[-1][0] < 199.8 else [])


def trim(points, a):
    """The bore where the narrower cone leaves WALL of tungsten, from the new tip on."""
    o = cone(a)
    z0 = max(points[0][0], z_of(a, nzm.BEAMPIPE_ROUT_CM) + 0.2)
    lid = lambda z: o(z) - WALL
    r = lambda z: nzm._interp(points, z)
    zs = sorted({z for z, _ in points if z > z0 + 1} | {z0 + 1})
    for (u, a_), (v, b_) in zip(points, points[1:]):        # where the bore meets the lid
        f, g = a_ - lid(u), b_ - lid(v)
        if f * g < 0:
            z = u + (v - u) * f / (f - g)
            if z > z0 + 1.01 and min(abs(z - q) for q in zs) > 1e-3:
                zs.append(z)
    return [(z0, min(r(z0), o(z0) - LIP))] + [(z, min(r(z), lid(z))) for z in sorted(zs)]


def plain(points, a, face):
    """No thin lip: the funnel's straight line runs on until it leaves face [cm] of tungsten below the cone."""
    (u, p), (v, q) = points[1], points[2]
    line, o = lambda z: p + (z - u) * (q - p) / (v - u), cone(a)
    if o(v) - q <= face:                                       # y99: no funnel, a flat face where the neck starts
        return points[2:]
    lo, hi = 10.0, v
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if o(m) - line(m) < face else (lo, m)
    return [(hi, line(hi))] + points[2:]


def cone(a):
    """Outer surface of a cone of a degrees from the collision point, inside k4geo's."""
    return lambda z: min(math.tan(math.radians(a)) * z, K4.r_out(z))


def z_of(a, r):
    """Where that surface has radius r (in front of 1 m)."""
    return max(r / math.tan(math.radians(a)), K4.z_tip + (r - K4.r_tip) / math.tan(math.radians(10)))


class Tip(round4.Tip):
    straight = False                        # the beam pipe runs straight into the tip's face; else a cone closes it

    def __init__(self, points, angle, label="", material="Tungsten_Alloy", layered=False):
        super().__init__(points, label=label, material=material)
        self.layered = layered              # polyethylene and cladding from 1 m on, as in k4geo
        self.angle, self.solid_mid = angle, True
        self.t = math.tan(math.radians(angle))
        k = (K4.r_end - K4.r_out(100.0)) / 495.0
        zm = (K4.r_out(100.0) - 100.0 * k) / (self.t - k) if self.t > k else 1e9
        self.z_meet = min(zm, 595.0)

    def outer(self, z):
        return min(self.t * z, K4.r_out(z))

    def to_dict(self):
        return {**super().to_dict(), "layered": self.layered, **({"straight_pipe": True} if self.straight else {})}

    def acceptance_deg(self):
        return self.angle

    def layers(self):
        """k4geo's layers from 1 m on, squeezed into the narrower surface: polyethylene and
        cladding keep their share of the radius, the core gets this bore up to 2 m."""
        s = lambda z: self.outer(z) / K4.r_out(z)
        zs = sorted({100.0, 200.0, nzm.Z_LINER_MID, 595.0, *np.arange(110.0, 200.0, 15), *np.arange(220.0, 595.0, 25),
                     *([self.z_meet] if 100 < self.z_meet < 595 else [])})
        liner = [(z, s(z) * (K4.liner_out(z) - K4.liner_t(z)), s(z) * K4.liner_out(z)) for z in zs]
        clad = [(z, s(z) * K4.clad_in(z), self.outer(z)) for z in zs]
        core = lambda z: s(z) * K4.core_out(z)
        tip = [q for q in self.planes(self.points[0][0], 200.0) if q[0] < 100] + [(100.0, nzm._interp(self.points, 100.0), self.outer(100.0))]
        z2 = sorted({z for z, _ in self.points if 100 < z < 200} | {z for z in zs if z <= 200})
        tip += [(z, nzm._interp(self.points, z), core(z)) for z in z2]
        back = [(z, K4.r_bore(z), core(z)) for z in zs if z >= 200]
        return {"TipW": tip, "BackW": back, "BackBCH": liner, "BackWCladding": clad}

    def planes(self, z0, z1):
        """Solid tungsten between z0 and z1, k4geo's bore beyond 2 m."""
        b = (lambda z: nzm._interp(self.points, z)) if z1 <= 200 else K4.r_bore
        zs = {z0, z1} | ({self.z_meet} if z0 < self.z_meet < z1 else set())
        if z1 <= 200:
            p = [q for q in self.points if z0 <= q[0] <= z1]
            p += [(z, b(z)) for z in zs - {q[0] for q in p}]
        else:
            p = [(z, b(z)) for z in zs]
        return [(z, r, self.outer(z)) for z, r in sorted(p)]

    def gdml(self):
        z0, zs = self.points[0][0], max(200.0, self.z_meet)
        solids, vols, places = [], [], []

        def add(name, mat, planes, mirror=False):
            solids.append(nzm._polycone(name + "_s", planes, mirror))
            vols.append(f'    <volume name="{name}"><materialref ref="{mat}"/><solidref ref="{name}_s"/></volume>')
            places.append(f'      <physvol name="{name}_pv"><volumeref ref="{name}"/></physvol>')
        z_in, z_out = z_of(self.angle, nzm.BEAMPIPE_RIN_CM), z_of(self.angle, nzm.BEAMPIPE_ROUT_CM)
        pcs = K4.polycones()
        for side, mirror in (("right", False), ("left", True)):
            if self.layered:
                for name, pl in self.layers().items():
                    add(f"{name}_{side}", "BCH2" if name == "BackBCH" else self.material, pl, mirror)
            else:
                add(f"TipW_{side}", self.material, self.planes(z0, 200.0), mirror)
            if zs > 200 and not self.layered:
                add(f"BackW_{side}", "Tungsten_Alloy", self.planes(200.0, zs), mirror)
            if zs < 595 and not self.layered:
                for name, key in (("BlockW", "NozzleW"), ("BlockBCH", "NozzleBCH"), ("BlockWCladding", "NozzleWCladding")):
                    mat, pl = pcs[key]
                    if key == "NozzleW":                     # the part behind the step at 1 m
                        pl = pl[[i for i, q in enumerate(pl) if abs(q[0] - 100.0) < 1e-9][-1]:]
                    add(f"{name}_{side}", mat, r2._clip(pl, zs, 595.0), mirror)
            if not self.straight:
                add(f"PipeCone_{side}", "Beryllium", [(z, self.outer(z) - 0.1 - EPS, self.outer(z) - EPS) for z in (z_in + EPS, z0 - EPS)], mirror)
        d = [(z_out, nzm.BEAMPIPE_ROUT_CM + EPS)] + [(z, self.outer(z) + EPS) for z in sorted({100.0, self.z_meet, 595.0})]
        add("Detector", "Vacuum", [(z, r, nzm.DETECTOR_RMAX_CM) for z, r in [(-z, r) for z, r in reversed(d)] + d])
        if self.straight:
            assert self.points[0][1] < nzm.BEAMPIPE_RIN_CM and self.outer(z0) > nzm.BEAMPIPE_ROUT_CM, "the pipe misses the face"
            z_in = z0
        solids.append(f'    <tube name="BeamPipe_s" rmin="{nzm.BEAMPIPE_RIN_CM}" rmax="{nzm.BEAMPIPE_ROUT_CM}" '
                      f'z="{2 * (z_in - EPS):.6f}" deltaphi="360" aunit="deg" lunit="cm"/>')
        vols.append('    <volume name="BeamPipe"><materialref ref="Beryllium"/><solidref ref="BeamPipe_s"/></volume>')
        places.append('      <physvol name="BeamPipe_pv"><volumeref ref="BeamPipe"/></physvol>')
        solids.append('    <box name="World_s" x="1400" y="1400" z="1490" lunit="cm"/>')
        return ('<?xml version="1.0"?>\n<!-- MAIA nozzle in a narrower cone; studies/maia_nozzle/narrow.py -->\n<gdml>\n' + nzm.MATERIALS
                + "  <solids>\n" + "\n".join(solids) + "\n  </solids>\n  <structure>\n" + "\n".join(vols)
                + '\n    <volume name="World"><materialref ref="Vacuum"/><solidref ref="World_s"/>\n' + "\n".join(places)
                + '\n    </volume>\n  </structure>\n  <setup name="Default" version="1.0">\n    <world ref="World"/>\n  </setup>\n</gdml>\n')


def tip(name):
    kind, a, var = re.fullmatch(r"([ckn])([\d.]+)(\w*)", name).groups()
    if var in WHOLE:
        return Tip(WHOLE[var], float(a), name, layered=True)
    m = re.fullmatch(r"(\w*?)([xy])(\d*)(i?)", var)              # x: no lip, the funnel ends in an edge; y: in a face of 1 cm, y25: 2.5 cm
    if m:
        t = Tip(plain(bore(m[1]), float(a), int(m[3]) / 10 if m[3] else {"x": LIP, "y": 1.0}[m[2]]), float(a), name, layered=True)
        t.straight = bool(m[4])
        return t
    if kind == "k":
        return Tip(trim(waist.W["k4geo"], float(a)), float(a), name, "Tungsten_Alloy")
    return Tip(trim(bore(var), float(a)), float(a), name, layered=kind == "n")


def stored(s, name):
    return Tip([tuple(p) for p in s["points"]], s["angle"], name, s["material"], s.get("layered", False))


def score(d, a, n_pool=P.N_POOL):
    """pool.score, plus the ECAL endcap extended down to the cone."""
    out, r0 = P.score(d, n_pool), occ.ECAL_E["rmin"]
    if a < 7.65:
        occ.ECAL_E["rmin"] = max(30.0, 2307.0 * math.tan(math.radians(a)))
        w = P.score(d, n_pool)
        occ.ECAL_E["rmin"] = r0
    else:
        w = out
    return out, w


def overlaps(text, n=40000):
    """Solids that overlap or are inside out at n random z, read from the GDML text."""
    S = {}
    for m in re.finditer(r'<polycone name="(\w+)_s".*?</polycone>', text, re.S):
        p = [tuple(float(re.search(k + r'="([-\d.eE+]+)"', l)[1]) for k in ("z", "rmin", "rmax")) for l in re.findall(r"<zplane[^>]*>", m[0])]
        S[m[1]] = p if p[0][0] < p[-1][0] else p[::-1]
    bad = set()
    for z in np.random.default_rng(1).uniform(-594.9, 594.9, n):
        iv = []
        for k, p in S.items():
            for (a, r0, R0), (c, r1, R1) in zip(p, p[1:]):
                if a < z < c:
                    f = (z - a) / (c - a)
                    iv.append((r0 + f * (r1 - r0), R0 + f * (R1 - R0), k))
        iv.sort()
        bad |= {(x[2], y[2], round(z)) for x, y in zip(iv, iv[1:]) if x[1] > y[0] + 1e-9} | {(x[2], "inside out", round(z)) for x in iv if x[1] <= x[0]}
    return bad


def versus(phys, ref, *names):
    """Hits relative to another shape, electron by electron."""
    b = P.score(P.OUT / phys / ref)
    for n in names:
        a = P.score(P.OUT / phys / n)
        l, e = search.loss(a, b)
        print(f"{n:6s} / {ref}: all three {np.exp(l):.3f}+-{np.exp(l) * e:.3f}  " + "  ".join(f"{k} {v[1]:.3f}+-{v[2]:.3f}" for k, v in P.ratio(a, b).items() if k in search.GOAL))


def table(phys):
    ref, _ = score(P.OUT / phys / "k4geo", 10)
    out = {}
    for d in sorted((P.OUT / phys).glob("*/shape.json")):
        s = json.loads(d.read_text())
        if s.get("angle", 10) == 10 and d.parent.name[0] != "n" and d.parent.name != "22c":
            continue
        a, w = score(d.parent, s["angle"])
        l, e = search.loss(a, ref)
        r, rw = P.ratio(a, ref), P.ratio(w, ref)
        out[d.parent.name] = {"angle": s["angle"], "eta": eta(s["angle"]), **r, "wide_ecal_n": rw["ecal_n"], "wide_ecal_n_intime": rw["ecal_n_intime"],
                              "all three": [float(np.exp(l)), float(np.exp(l) * e)], "points": s["points"]}
    for n, v in sorted(out.items(), key=lambda q: (-q[1]["angle"], q[0])):
        print(f"{n:9s} {v['angle']:4.1f} deg eta {v['eta']:.2f}  all three {v['all three'][0]:.3f}+-{v['all three'][1]:.3f}  "
              + "  ".join(f"{k} {v[k][1]:.3f}+-{v[k][2]:.3f}" for k in (*search.GOAL, "wide_ecal_n", "wide_ecal_n_intime")))
    (Path(r2.HERE) / "results" / f"narrow_{phys}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "list":
        for n in a[1:] or ["c9", "c8", "c7", "c6", "c5", "c4", "k8"]:
            t = tip(n).check()
            assert not overlaps(t.gdml()), overlaps(t.gdml())
            print(n, f"eta {eta(t.angle):.2f} meets k4geo at {t.z_meet:.0f} cm", [(round(z, 1), round(r, 2)) for z, r in t.points])
    elif a[0] == "run":
        for n in a[2:]:
            P.run(a[1], {n: tip(n).check()})
    elif a[0] == "versus":
        versus(*a[1:])
    elif a[0] == "table":
        table(a[1])
    elif a[0] == "export":
        t = tip(a[1]).check()
        d = Path(r2.HERE) / "best" / f"{t.angle:g}deg"
        d.mkdir(parents=True, exist_ok=True)
        (d / "nozzle_opt.gdml").write_text(t.gdml())
        (d / "best.json").write_text(json.dumps({"shape": a[1], "angle_deg": t.angle, "eta": eta(t.angle), "meets_k4geo_at_cm": t.z_meet, "bore_cm": t.points,
                                                 "planes_z_rmin_rmax_cm": t.layers()}, indent=1, default=float))
    elif a[0] == "full":
        import winner
        winner.full(a[1])
