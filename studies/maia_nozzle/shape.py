"""A continuous shape space for the nozzle TIP, and the staged geometry that
makes evaluating it cheap.

Staging
-------
The nozzle is cut at |z| = Z_CUT = 1 m, where the k4geo outer cone ends and
the layered section (W core / BCH2 liner / W cladding) begins:

  stage A (once)   the layered blocks at 1 m < |z| < 5.95 m are the k4geo ones;
                   everything at |z| < 1 m inside the 10-degree acceptance line
                   (both tips, the bore, the IP region inside the Be pipe) is
                   one vacuum volume `TipZone` that ABSORBS: a track entering it
                   is recorded (HepMC status 1) and stopped. Tracks entering the
                   `Detector` directly are recorded too (status 101).
  stage B (per     the same geometry with `TipZone` replaced by a candidate's
  shape)           two tungsten tips; the stage-A status-1 particles are
                   replayed from where they crossed. Leak = stage-A detector
                   crossings (fixed) + stage-B detector crossings.

This is exact except for particles that would have crossed the |z| = 1 m
cut more than once (backscatter from the tip into the upstream block and
back); `staged_check` measures that against full simulations.

Shape space (right-hand nozzle; the left one is its mirror image)
------------------------------------------------------------------
  z_tip              where the tip starts, 4-13 cm
  r_mouth            bore radius at z_tip (<= outer radius there: a knife edge)
  r15 r30 r50 r75    bore radius at z = 15, 30, 50, 75 cm
  r100               bore radius at z = 100 cm (the fixed block continues at
                     the k4geo 3 mm waist, so r100 > 3 mm leaves a step)
The bore is piecewise linear through these points. The outer surface is the
k4geo 10-degree line r = 1 cm + tan(10 deg) (z - 6 cm), so the acceptance
never changes. Constraints: every bore radius >= 3 mm (the k4geo minimum
aperture) and <= min(outer - 3 mm wall, 15 mm), the mouth <= the outer
radius. k4geo itself is the point (6, 10, 6, 5.47, 4.76, 3.88, 3) mm-ish.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

import nozzle as nzm

Z_CUT = 100.0
Z_CTRL = (15.0, 30.0, 50.0, 75.0, 100.0)
TAN10 = math.tan(math.radians(10.0))
R_FLOOR = 0.3
R_CAP = 1.5
WALL = 0.3
Z_PIPE_IN = 6.0 + (nzm.BEAMPIPE_RIN_CM - 1.0) / TAN10   # 10-deg line meets r = 2.3 cm

NAMES = ("z_tip", "r_mouth", "r15", "r30", "r50", "r75", "r100")


def r_out(z, angle_deg=10.0):
    """Outer surface: the k4geo line through (6 cm, 1 cm), at angle_deg."""
    return 1.0 + math.tan(math.radians(angle_deg)) * (z - 6.0)


def z_pipe_in(angle_deg=10.0):
    """Where the outer surface meets the Be pipe's inner radius."""
    return 6.0 + (nzm.BEAMPIPE_RIN_CM - 1.0) / math.tan(math.radians(angle_deg))


@dataclass
class Tip:
    z_tip: float = 6.0
    r_mouth: float = 1.0
    r15: float = 0.6
    r30: float = 0.6 - 0.3 * 15 / 85
    r50: float = 0.6 - 0.3 * 35 / 85
    r75: float = 0.6 - 0.3 * 60 / 85
    r100: float = 0.3

    def vector(self):
        return np.array([getattr(self, n) for n in NAMES])

    @classmethod
    def from_vector(cls, v):
        return cls(**{n: float(x) for n, x in zip(NAMES, v)})

    def bore(self):
        return [(self.z_tip, self.r_mouth)] + list(zip(Z_CTRL, (self.r15, self.r30, self.r50,
                                                                self.r75, self.r100)))

    def violations(self):
        out = []
        if not 4.0 <= self.z_tip <= 13.0:
            out.append("z_tip outside 4-13 cm")
        if not R_FLOOR <= self.r_mouth <= r_out(self.z_tip):
            out.append("mouth")
        for z, r in self.bore()[1:]:
            if not R_FLOOR - 1e-9 <= r <= min(r_out(z) - WALL, R_CAP) + 1e-9:
                out.append(f"bore at z={z}")
        return out

    def polycone(self, angle_deg=10.0):
        """(z, rmin, rmax) planes of the +z tip, z_tip .. Z_CUT."""
        return [(z, r, r_out(z, angle_deg)) for z, r in self.bore()]

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ bounds
def bounds():
    """Box for the optimiser; the per-z upper bound on the bore is enforced
    by Tip.violations (it depends on nothing but z, so it is a box too)."""
    lo = [4.0, R_FLOOR] + [R_FLOOR] * len(Z_CTRL)
    hi = [13.0, r_out(13.0)] + [min(r_out(z) - WALL, R_CAP) for z in Z_CTRL]
    return np.array(lo), np.array(hi)


# ------------------------------------------------------------------ geometry
def _fixed_blocks(back=None):
    """Layered section at Z_CUT <= z <= 595 cm (right-hand side): k4geo's,
    or that of `back` (an nzm.Nozzle, e.g. a slimmer outer cone)."""
    pcs = (back or nzm.Nozzle()).polycones()
    core = pcs["NozzleW"][1]
    k = [i for i, p in enumerate(core) if abs(p[0] - Z_CUT) < 1e-9][-1]   # after the step
    out = {"BlockW": ("Tungsten_Alloy", core[k:]),
           "BlockBCH": pcs["NozzleBCH"],
           "BlockWCladding": pcs["NozzleWCladding"]}
    for name in pcs:          # a hollowed core (Nozzle.cavity) and its layers
        if name in ("NozzleWOuter", "NozzleFill") or name.startswith(("NozzleTag", "NozzleSi", "NozzleSkin")):
            out[name.replace("Nozzle", "Block")] = pcs[name]
    return out


def tipzone_planes():
    return [(-Z_CUT, 0.0, r_out(Z_CUT)), (-Z_PIPE_IN, 0.0, nzm.BEAMPIPE_RIN_CM),
            (Z_PIPE_IN, 0.0, nzm.BEAMPIPE_RIN_CM), (Z_CUT, 0.0, r_out(Z_CUT))]


def gdml(tip: Tip | None, back=None, tip_material="Tungsten_Alloy") -> str:
    """back: an nzm.Nozzle for the layered section (its angle_deg also sets
    the tip's outer cone, so a wider acceptance cone is one consistent solid)."""
    angle = back.angle_deg if back is not None else 10.0
    zpi = z_pipe_in(angle)
    """tip=None: stage-A geometry (TipZone absorber); else stage B."""
    ref = nzm.Nozzle()
    det, _ = nzm.detector_planes(back or ref)
    solids, vols, places = [], [], []

    def add(name, mat, planes, mirror):
        solids.append(nzm._polycone(name + "_s", planes, mirror))
        vols.append(f'    <volume name="{name}"><materialref ref="{mat}"/>'
                    f'<solidref ref="{name}_s"/></volume>')
        places.append(f'      <physvol name="{name}_pv"><volumeref ref="{name}"/></physvol>')

    for side, mirror in (("right", False), ("left", True)):
        for name, (mat, planes) in _fixed_blocks(back).items():
            add(f"{name}_{side}", mat, planes, mirror)
        if tip is not None:
            add(f"TipW_{side}", tip_material, tip.polycone(angle), mirror)
    if tip is None:
        add("TipZone", "Vacuum", tipzone_planes(), False)
    add("Detector", "Vacuum", det, False)
    solids.append(f'    <tube name="BeamPipe_s" rmin="{nzm.BEAMPIPE_RIN_CM}" '
                  f'rmax="{nzm.BEAMPIPE_ROUT_CM}" z="{2 * (zpi - nzm.EPS):.6f}" '
                  f'deltaphi="360" aunit="deg" lunit="cm"/>')
    vols.append('    <volume name="BeamPipe"><materialref ref="Beryllium"/>'
                '<solidref ref="BeamPipe_s"/></volume>')
    places.append('      <physvol name="BeamPipe_pv"><volumeref ref="BeamPipe"/></physvol>')
    solids.append('    <box name="World_s" x="1400" y="1400" z="1490" lunit="cm"/>')
    world = ('    <volume name="World"><materialref ref="Vacuum"/><solidref ref="World_s"/>\n'
             + "\n".join(places) + "\n    </volume>")
    label = "stage A (TipZone absorber)" if tip is None else f"stage B tip {tip.to_dict()}"
    return (f'<?xml version="1.0"?>\n<!-- MAIA nozzle, staged: {label}\n'
            f'     generated by studies/maia_nozzle/shape.py -->\n<gdml>\n' + nzm.MATERIALS
            + "  <solids>\n" + "\n".join(solids) + "\n  </solids>\n  <structure>\n"
            + "\n".join(vols) + "\n" + world + "\n  </structure>\n"
            '  <setup name="Default" version="1.0">\n    <world ref="World"/>\n'
            "  </setup>\n</gdml>\n")


class TipNozzle:
    """A Tip as a complete nozzle for evaluate.evaluate (full, unstaged
    simulation): the stage-B geometry with the tip, i.e. tip + k4geo blocks."""

    def __init__(self, tip: Tip, label: str, back=None):
        self.tip, self.label, self.back = tip, label, back

    def validate(self):
        if self.back is not None:
            self.back.validate()
        bad = self.tip.violations()
        if bad:
            raise ValueError(f"{self.label}: {bad}")
        return self

    def write(self, path):
        from pathlib import Path
        Path(path).write_text(gdml(self.tip, self.back))
        return path

    def to_dict(self):
        d = {"tip": self.tip.to_dict(), "label": self.label}
        if self.back is not None:
            d["back"] = self.back.to_dict()
        return d

    def acceptance_deg(self):
        return nzm.Nozzle().acceptance_deg()     # the outer line is k4geo's

    def tungsten_volume_l(self):
        ref = nzm.Nozzle()
        full = (self.back or ref).tungsten_volume_l()
        def tipvol(planes):
            v = 0.0
            for (z0, a0, b0), (z1, a1, b1) in zip(planes, planes[1:]):
                h = z1 - z0
                cone = lambda r0, r1: math.pi * h / 3 * (r0 * r0 + r0 * r1 + r1 * r1)
                v += cone(b0, b1) - cone(a0, a1)
            return v / 1000.0
        a = self.back.angle_deg if self.back is not None else 10.0
        return full - tipvol(Tip().polycone(a)) + tipvol(self.tip.polycone(a))


def check_k4geo():
    """The default Tip + fixed blocks are the k4geo nozzle, plane for plane."""
    t = Tip()
    full = nzm.Nozzle().polycones()["NozzleW"][1]
    k = [i for i, p in enumerate(full) if abs(p[0] - Z_CUT) < 1e-9][0]
    want = {round(p[0], 6): p for p in full[:k + 1]}
    for z, a, b in t.polycone():
        if round(z, 6) in want:
            wz, wa, wb = want[round(z, 6)]
            assert abs(a - wa) < 1e-9 and abs(b - wb) < 1e-6, (z, a, b, wa, wb)
        else:   # an extra plane must lie on k4geo's straight segments
            assert abs(a - nzm.Nozzle().r_bore(z)) < 1e-9, (z, a)
            assert abs(b - nzm.Nozzle().r_out(z)) < 1e-6, (z, b)
    assert not t.violations()
    return True


if __name__ == "__main__":
    check_k4geo()
    lo, hi = bounds()
    print("k4geo tip:", Tip().vector().round(4))
    print("bounds lo:", lo.round(3), "\n       hi:", hi.round(3))
