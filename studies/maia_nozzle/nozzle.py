"""The MAIA nozzle, parametrised, written as GDML for GDMLTargetPractice.

The reference shape is read straight from key4hep/k4geo
(`k4geo/Nozzle_10deg_v0.xml`, vendored next to this file with its commit in
`k4geo/PROVENANCE`): the DD4hep constants are evaluated and the six polycones
(tungsten core, borated-polyethylene liner, tungsten cladding, x2 for the two
sides) are rebuilt from them. `Nozzle()` with no arguments reproduces those
z-planes exactly -- `check_reference()` asserts it -- and every other
`Nozzle(...)` is a variant of the same construction:

    outer surface   r_out(z) = r_tip + tan(angle) (z - z_tip)  up to z_kink,
                    then a straight line to r_end at z_end   (the acceptance)
    bore            piecewise-linear through `bore` = [(z, r), ...]
    core / liner /  the k4geo layering behind z_kink: W core, BCH2 liner of
    cladding        thickness  liner_scale x (k4geo thickness), W cladding of
                    thickness clad_t under the outer surface

Around the nozzles the file carries what the leakage is scored against:

    Detector        vacuum envelope = everything OUTSIDE the nozzles and the
                    beam pipe, out to r = 6.4 m and |z| = z_end. A track
                    crossing INTO it is a particle the nozzle radiated into the
                    detector (g4sim: /analysis/exitEnter + exitKill).
    BeamPipe        the MAIA beryllium pipe, r = 2.3-2.4 cm, between the tips.

Lengths are cm throughout (the k4geo file's own unit).
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
K4GEO_XML = HERE / "k4geo" / "Nozzle_10deg_v0.xml"

# From MAIA_v0.xml / Beampipe_o1_v01_02.xml (the nozzle file uses Nozzle_zmin
# but does not define it).
NOZZLE_ZMIN_CM = 6.0
BEAMPIPE_RIN_CM = 2.3
BEAMPIPE_ROUT_CM = 2.4
DETECTOR_RMAX_CM = 640.0
EPS = 1e-4          # cm: 1 um clearance between touching volumes
SENSOR_T = 0.01     # cm: active silicon of a tracking layer
SKIN_T = 0.1        # cm: tungsten next to a sensor, simulated with a finer cut

# Beam stay-clear: the k4geo bore from the waist outwards is the 5-sigma
# envelope of the 5 TeV beam (eps_N = 25 um, beta* = 1.5 mm, sigma ~ z * 0.59
# mrad): 0.30 cm at 1 m, 1.78 cm at 5.95 m. A variant's bore may open up but
# never cut inside max(this line, 3 mm) -- the k4geo minimum aperture.
R_FLOOR_CM = 0.3


def stay_clear(z):
    """Minimum bore radius [cm] at |z| [cm]."""
    line = 0.3 + (1.78 - 0.3) / (595.0 - 100.0) * (abs(z) - 100.0)
    return max(R_FLOOR_CM, line)


# ---------------------------------------------------------------- k4geo reader
def _k4geo_constants(path=K4GEO_XML):
    root = ET.parse(path).getroot()
    ns = {"cm": 1.0, "mm": 0.1, "m": 100.0, "degree": math.pi / 180.0,
          "tan": math.tan, "Nozzle_zmin": NOZZLE_ZMIN_CM}
    for c in root.iter("constant"):
        ns[c.get("name")] = eval(c.get("value"), {"__builtins__": {}}, ns)
    return root, ns


def k4geo_polycones(path=K4GEO_XML):
    """{detector name: (material, [(z, rmin, rmax), ...])} evaluated from k4geo."""
    root, ns = _k4geo_constants(path)
    out = {}
    for det in root.iter("detector"):
        mat = det.find("material").get("name")
        planes = [tuple(eval(zp.get(k), {"__builtins__": {}}, ns)
                        for k in ("z", "rmin", "rmax"))
                  for zp in det.findall("zplane")]
        out[det.get("name")] = (mat, planes)
    return out


# ------------------------------------------------------------- parametrisation
def _interp(points, z):
    """Piecewise-linear interpolation through [(z, r), ...] (z ascending)."""
    for (z0, r0), (z1, r1) in zip(points, points[1:]):
        if z0 <= z <= z1:
            return r0 if z1 == z0 else r0 + (r1 - r0) * (z - z0) / (z1 - z0)
    raise ValueError(f"z={z} outside {points[0][0]}..{points[-1][0]}")


# k4geo liner: outer radius at 204.48824 cm sits 0.0789 cm inside the
# cladding's inner cone, and the liner thickness profile is fixed by its
# z-planes. Kept as offsets so the default Nozzle() is the k4geo nozzle.
Z_LINER_MID = 204.48824
LINER_T = {100.0: 13.57473619 - 13.48473619,
           Z_LINER_MID: 21.3958448184 - 13.48473619,
           595.0: 51.0 - 43.01}
LINER_MID_OFFSET = None      # filled below from k4geo


@dataclass
class Nozzle:
    angle_deg: float = 10.0          # outer cone half-angle, tip -> z_kink
    z_tip: float = NOZZLE_ZMIN_CM    # where the nozzle starts
    r_tip: float = 1.0               # outer radius at z_tip
    z_kink: float = 100.0            # end of the cone / start of the layering
    z_end: float = 595.0
    r_end: float = 55.0              # outer radius at z_end
    bore: list = field(default_factory=lambda: [(6.0, 1.0), (15.0, 0.6),
                                                (100.0, 0.3), (595.0, 1.78)])
    liner_scale: float = 1.0         # BCH2 thickness / k4geo thickness
    clad_t: float = 4.0              # W cladding thickness
    # hollow core behind the tip: {z0, z1 [cm], wall_in [cm of W kept around
    # the bore], wall_out [cm of W kept under the liner], fill (material)}
    cavity: dict | None = None
    # z [cm] of 1 mm vacuum discs filling an EMPTY cavity's cross-section:
    # scoring planes for a forward muon tagger (NozzleTag<k>)
    tag_planes: tuple = ()
    # z [cm] of slots through the core for tracking layers: {z: (...), width,
    # wall [cm of W kept around the bore]}, each with a silicon disc in its middle
    slots: dict | None = None
    # True: tag_planes are silicon, not vacuum
    silicon: bool = False
    label: str = "k4geo MAIA_v0"

    # -- profiles ---------------------------------------------------------
    def r_out(self, z):
        if z <= self.z_kink:
            return self.r_tip + math.tan(math.radians(self.angle_deg)) * (z - self.z_tip)
        rk = self.r_out(self.z_kink)
        return rk + (self.r_end - rk) * (z - self.z_kink) / (self.z_end - self.z_kink)

    def r_bore(self, z):
        return _interp(self.bore, z)

    def clad_in(self, z):
        return self.r_out(z) - self.clad_t

    def liner_out(self, z):
        if z <= Z_LINER_MID:
            pts = [(self.z_kink, self.clad_in(self.z_kink)),
                   (Z_LINER_MID, self.clad_in(Z_LINER_MID) - LINER_MID_OFFSET)]
        else:
            pts = [(Z_LINER_MID, self.clad_in(Z_LINER_MID) - LINER_MID_OFFSET),
                   (self.z_end, self.clad_in(self.z_end))]
        return _interp(pts, z)

    def liner_t(self, z):
        pts = sorted(LINER_T.items())
        pts[0] = (self.z_kink, pts[0][1])
        return self.liner_scale * _interp(pts, z)

    def core_out(self, z):
        """W core outer radius behind z_kink (just inside the liner)."""
        if self.liner_scale > 0:
            return self.liner_out(z) - self.liner_t(z) - 0.01
        return self.clad_in(z) - 0.01

    # -- polycones (right-hand side, z > 0) -------------------------------
    def _zs(self, lo, hi, extra=()):
        zs = {lo, hi, Z_LINER_MID, *extra, *(z for z, _ in self.bore)}
        return sorted(z for z in zs if lo <= z <= hi)

    def polycones(self):
        """{name: (material, [(z, rmin, rmax)...])} for the +z nozzle."""
        core = [(z, self.r_bore(z), self.r_out(z))
                for z in self._zs(self.z_tip, self.z_kink)]
        cav = self.cavity
        if self.slots is not None:
            core += self._slotted_core()
        elif cav is None:
            core += [(z, self.r_bore(z), self.core_out(z))
                     for z in self._zs(self.z_kink, self.z_end)]
        else:
            z0, z1 = cav["z0"], cav["z1"]
            hole_in = lambda z: self.r_bore(z) + cav["wall_in"]
            hole_out = lambda z: self.core_out(z) - cav["wall_out"]
            for z in self._zs(self.z_kink, self.z_end, extra=(z0, z1)):
                rb, rc = self.r_bore(z), self.core_out(z)
                if z == z0:
                    core += [(z, rb, rc), (z, rb, hole_in(z))]
                elif z == z1:
                    core += [(z, rb, hole_in(z)), (z, rb, rc)]
                elif z0 < z < z1:
                    core.append((z, rb, hole_in(z)))
                else:
                    core.append((z, rb, rc))
        out = {"NozzleW": ("Tungsten_Alloy", core)}
        if cav is not None:
            zc = self._zs(cav["z0"], cav["z1"])
            if cav["wall_out"] > 0:
                out["NozzleWOuter"] = ("Tungsten_Alloy",
                                       [(z, hole_out(z), self.core_out(z)) for z in zc])
            if cav.get("fill", "Vacuum") != "Vacuum":
                out["NozzleFill"] = (cav["fill"], [(z, hole_in(z), hole_out(z)) for z in zc])
            for k, zt in enumerate(self.tag_planes if self.silicon else ()):
                out[f"NozzleSi{k}"] = ("Silicon", [(z, hole_in(z) + 0.05, hole_out(z) - 0.05)
                                                   for z in (zt, zt + SENSOR_T)])
            for k, zt in enumerate(() if self.silicon else self.tag_planes):
                out[f"NozzleTag{k}"] = ("Vacuum", [(z, hole_in(z) + 0.05, hole_out(z) - 0.05)
                                                   for z in (zt, zt + 0.1)])
        if self.slots is not None:
            wall = self.slots["wall"]
            ring = lambda z0, z1, g=0.0: [(z, self.r_bore(z) + wall + g, self.core_out(z) - g)
                                          for z in (z0, z1)]
            for k, (z0, z1) in enumerate(self.slot_edges()):
                zt = self.slots["z"][k]
                out[f"NozzleSkin{k}a"] = ("Tungsten_Alloy", ring(z0 - SKIN_T, z0))
                out[f"NozzleSkin{k}b"] = ("Tungsten_Alloy", ring(z1, z1 + SKIN_T))
                out[f"NozzleSi{k}"] = ("Silicon", ring(zt, zt + SENSOR_T, 0.05))
        if self.liner_scale > 0:
            out["NozzleBCH"] = ("BCH2", [
                (z, self.liner_out(z) - self.liner_t(z), self.liner_out(z))
                for z in (self.z_kink, Z_LINER_MID, self.z_end)])
        out["NozzleWCladding"] = ("Tungsten_Alloy", [
            (z, self.clad_in(z), self.r_out(z)) for z in (self.z_kink, self.z_end)])
        return out

    def slot_edges(self):
        w = self.slots["width"]
        return [(z - w / 2, z + w / 2) for z in self.slots["z"]]

    def _slotted_core(self):
        """Core planes behind z_kink, opened at every slot (and its skins, the
        1 mm of tungsten facing the sensor, separate volumes with a finer cut)."""
        wall = self.slots["wall"]
        rb, rc = self.r_bore, self.core_out
        cuts = [(a - SKIN_T, b + SKIN_T) for a, b in self.slot_edges()]
        planes = []
        for z in self._zs(self.z_kink, self.z_end, extra=[z for c in cuts for z in c]):
            hit = next((c for c in cuts if c[0] <= z <= c[1]), None)
            if hit is None:
                planes.append((z, rb(z), rc(z)))
            elif z == hit[0]:
                planes += [(z, rb(z), rc(z)), (z, rb(z), rb(z) + wall)]
            elif z == hit[1]:
                planes += [(z, rb(z), rb(z) + wall), (z, rb(z), rc(z))]
            else:
                planes.append((z, rb(z), rb(z) + wall))
        return planes

    # -- checks -------------------------------------------------------------
    def validate(self):
        errs = []
        if self.slots is not None:
            if self.cavity is not None or self.tag_planes:
                errs.append("slots go in a solid core")
            e = [(a - SKIN_T, b + SKIN_T) for a, b in self.slot_edges()]
            if any(a[1] >= b[0] for a, b in zip(e, e[1:])) or e[0][0] <= self.z_kink \
                    or e[-1][1] >= self.z_end:
                errs.append("slots must be ordered, apart, and inside the layered section")
            if any(self.r_bore(z) + self.slots["wall"] + 0.5 > self.core_out(z)
                   for z in self.slots["z"]):
                errs.append("slot thinner than 5 mm")
        if self.bore[0][0] != self.z_tip or self.bore[-1][0] != self.z_end:
            errs.append("bore must span z_tip..z_end")
        for z in self._zs(self.z_tip, self.z_end, extra=range(10, 600, 5)):
            rb = self.r_bore(z)
            if z >= 15.0 and rb < stay_clear(z) - 1e-9:
                errs.append(f"bore {rb:.3f} cm inside the beam stay-clear "
                            f"{stay_clear(z):.3f} cm at z={z}")
            rmax = self.r_out(z) if z <= self.z_kink else self.core_out(z)
            if rb > rmax + 1e-9:
                errs.append(f"bore {rb:.3f} > material {rmax:.3f} at z={z}")
        if self.tag_planes and (self.cavity is None
                                or self.cavity.get("fill", "Vacuum") != "Vacuum"
                                or not all(self.cavity["z0"] < z < self.cavity["z1"] - 0.1
                                           for z in self.tag_planes)):
            errs.append("tag planes need an empty cavity around them")
        if self.cavity is not None:
            c = self.cavity
            if not self.z_kink < c["z0"] < c["z1"] < self.z_end:
                errs.append("cavity must lie inside the layered section")
            for z in self._zs(c["z0"], c["z1"]):
                if self.r_bore(z) + c["wall_in"] + 0.5 > self.core_out(z) - c["wall_out"]:
                    errs.append(f"cavity thinner than 5 mm at z={z}")
        if self.liner_scale > 0:
            for z in (self.z_kink, Z_LINER_MID, self.z_end):
                if self.liner_out(z) - self.liner_t(z) - 0.01 <= self.r_bore(z):
                    errs.append(f"liner reaches the bore at z={z}")
        if errs:
            raise ValueError(f"{self.label}: " + "; ".join(errs))
        return self

    def tungsten_volume_l(self):
        """Tungsten volume of ONE nozzle [litres] (cost/weight figure)."""
        v = 0.0
        for name, (mat, planes) in self.polycones().items():
            if mat != "Tungsten_Alloy":
                continue
            for (z0, a0, b0), (z1, a1, b1) in zip(planes, planes[1:]):
                h = z1 - z0
                if h <= 0:
                    continue
                cone = lambda r0, r1: math.pi * h / 3 * (r0 * r0 + r0 * r1 + r1 * r1)
                v += cone(b0, b1) - cone(a0, a1)
        return v / 1000.0

    def acceptance_deg(self):
        """Smallest polar angle seen from the IP past the nozzle (the cone the
        detector loses): max over z of atan(r_out/z)."""
        return max(math.degrees(math.atan2(self.r_out(z), z))
                   for z in [self.z_tip + 0.5 * i for i in range(1, 2 * int(self.z_end))]
                   if z <= self.z_end)

    def to_dict(self):
        return asdict(self)


def _init_offsets():
    global LINER_MID_OFFSET
    ref = k4geo_polycones()
    clad = ref["NozzleWCludding_right"][1]
    (za, ra, _), (zb, rb, _) = clad
    clad_mid = ra + (rb - ra) * (Z_LINER_MID - za) / (zb - za)
    liner_mid = ref["NozzleBCH_right"][1][1][2]
    LINER_MID_OFFSET = clad_mid - liner_mid


_init_offsets()


def check_reference(tol=1e-6):
    """Assert Nozzle() == the k4geo z-planes (right-hand side)."""
    ref = k4geo_polycones()
    mine = Nozzle().polycones()
    pairs = {"NozzleW": "NozzleW_right", "NozzleBCH": "NozzleBCH_right",
             "NozzleWCladding": "NozzleWCludding_right"}
    for m, r in pairs.items():
        a, b = mine[m][1], ref[r][1]
        assert len(a) == len(b), f"{m}: {len(a)} z-planes vs k4geo {len(b)}"
        for pa, pb in zip(a, b):
            assert all(abs(x - y) < tol for x, y in zip(pa, pb)), f"{m}: {pa} vs k4geo {pb}"
        assert mine[m][0] == ref[r][0], (m, mine[m][0], ref[r][0])
    return True


# ------------------------------------------------------------------ GDML out
MATERIALS = """\
  <materials>
    <element name="H_e"  formula="H"  Z="1"><atom unit="g/mole" value="1.00794"/></element>
    <element name="B_e"  formula="B"  Z="5"><atom unit="g/mole" value="10.811"/></element>
    <element name="C_e"  formula="C"  Z="6"><atom unit="g/mole" value="12.0107"/></element>
    <element name="Be_e" formula="Be" Z="4"><atom unit="g/mole" value="9.012182"/></element>
    <element name="Si_e" formula="Si" Z="14"><atom unit="g/mole" value="28.0855"/></element>
    <element name="Nb_e" formula="Nb" Z="41"><atom unit="g/mole" value="92.90637"/></element>
    <element name="Sn_e" formula="Sn" Z="50"><atom unit="g/mole" value="118.71"/></element>
    <element name="Fe_e" formula="Fe" Z="26"><atom unit="g/mole" value="55.845"/></element>
    <element name="Ni_e" formula="Ni" Z="28"><atom unit="g/mole" value="58.6934"/></element>
    <element name="Cu_e" formula="Cu" Z="29"><atom unit="g/mole" value="63.546"/></element>
    <element name="W_e"  formula="W"  Z="74"><atom unit="g/mole" value="183.84"/></element>
    <element name="U_e"  formula="U"  Z="92"><atom unit="g/mole" value="238.029"/></element>
    <!-- k4geo MuColl/MAIA/compact/MAIA_v0/materials.xml -->
    <material name="Tungsten_Alloy" state="solid">
      <D unit="g/cm3" value="18.0"/>
      <fraction n="0.95"  ref="W_e"/>
      <fraction n="0.035" ref="Ni_e"/>
      <fraction n="0.015" ref="Cu_e"/>
    </material>
    <!-- candidate tip materials (bounds on what density buys) -->
    <material name="Tungsten_Pure" state="solid">
      <D unit="g/cm3" value="19.3"/>
      <fraction n="1.0" ref="W_e"/>
    </material>
    <material name="Uranium_Depleted" state="solid">
      <D unit="g/cm3" value="19.05"/>
      <fraction n="1.0" ref="U_e"/>
    </material>
    <material name="BCH2" state="solid">
      <D unit="g/cm3" value="0.93"/>
      <fraction n="0.5"  ref="H_e"/>
      <fraction n="0.25" ref="B_e"/>
      <fraction n="0.25" ref="C_e"/>
    </material>
    <material name="Silicon" state="solid">
      <D unit="g/cm3" value="2.33"/>
      <fraction n="1.0" ref="Si_e"/>
    </material>
    <!-- superconducting cable as in the v0.8 lattice GDML (without its 3% Ta) -->
    <material name="Nb3Sn_Cable" state="solid">
      <D unit="g/cm3" value="8.804"/>
      <fraction n="0.6047" ref="Cu_e"/>
      <fraction n="0.3169" ref="Nb_e"/>
      <fraction n="0.0784" ref="Sn_e"/>
    </material>
    <material name="Steel" state="solid">
      <D unit="g/cm3" value="7.87"/>
      <fraction n="1.0" ref="Fe_e"/>
    </material>
    <material name="Beryllium" state="solid">
      <D unit="g/cm3" value="1.848"/>
      <fraction n="1.0" ref="Be_e"/>
    </material>
    <material name="Graphite" state="solid">
      <D unit="g/cm3" value="1.85"/>
      <fraction n="1.0" ref="C_e"/>
    </material>
    <material name="Vacuum" state="gas">
      <D unit="g/cm3" value="1e-25"/>
      <fraction n="1.0" ref="H_e"/>
    </material>
  </materials>
"""


def _polycone(name, planes, mirror=False):
    if mirror:
        planes = [(-z, a, b) for z, a, b in reversed(planes)]
    zp = "\n".join(f'      <zplane z="{z:.6f}" rmin="{a:.6f}" rmax="{b:.6f}"/>'
                   for z, a, b in planes)
    return (f'    <polycone name="{name}" startphi="0" deltaphi="360" '
            f'aunit="deg" lunit="cm">\n{zp}\n    </polycone>')


def detector_planes(nz: Nozzle):
    """Detector envelope z-planes: rmin follows the nozzle's outer surface,
    or the beam pipe's outer radius where that is larger (near the IP)."""
    z_bp = nz.z_tip + (BEAMPIPE_ROUT_CM - nz.r_tip) / math.tan(math.radians(nz.angle_deg))
    right = [(z_bp, BEAMPIPE_ROUT_CM + EPS)]
    for z in sorted({nz.z_kink, nz.z_end}):
        if z > z_bp:
            right.append((z, nz.r_out(z) + EPS))
    left = [(-z, r) for z, r in reversed(right)]
    return [(z, r, DETECTOR_RMAX_CM) for z, r in left + right], z_bp


def gdml(nz: Nozzle) -> str:
    nz.validate()
    pcs = nz.polycones()
    det, z_bp = detector_planes(nz)
    # beam pipe: Be from where the nozzle surface passes r_in, between the tips
    z_bpin = nz.z_tip + (BEAMPIPE_RIN_CM - nz.r_tip) / math.tan(math.radians(nz.angle_deg))
    solids, vols, places = [], [], []
    for side, mirror in (("right", False), ("left", True)):
        for name, (mat, planes) in pcs.items():
            sname = f"{name}_{side}"
            solids.append(_polycone(sname + "_s", planes, mirror))
            vols.append(f'    <volume name="{sname}"><materialref ref="{mat}"/>'
                        f'<solidref ref="{sname}_s"/></volume>')
            places.append(f'      <physvol name="{sname}_pv"><volumeref ref="{sname}"/></physvol>')
    solids.append(_polycone("Detector_s", det))
    solids.append(f'    <tube name="BeamPipe_s" rmin="{BEAMPIPE_RIN_CM}" rmax="{BEAMPIPE_ROUT_CM}" '
                  f'z="{2 * (z_bpin - EPS):.6f}" deltaphi="360" aunit="deg" lunit="cm"/>')
    half_z = nz.z_end + 150.0
    solids.append(f'    <box name="World_s" x="1400" y="1400" z="{2 * half_z:.1f}" lunit="cm"/>')
    vols += ['    <volume name="Detector"><materialref ref="Vacuum"/><solidref ref="Detector_s"/></volume>',
             '    <volume name="BeamPipe"><materialref ref="Beryllium"/><solidref ref="BeamPipe_s"/></volume>']
    places += ['      <physvol name="Detector_pv"><volumeref ref="Detector"/></physvol>',
               '      <physvol name="BeamPipe_pv"><volumeref ref="BeamPipe"/></physvol>']
    world = ('    <volume name="World"><materialref ref="Vacuum"/><solidref ref="World_s"/>\n'
             + "\n".join(places) + "\n    </volume>")
    hdr = (f"<?xml version=\"1.0\"?>\n<!-- MAIA nozzle variant: {nz.label}\n"
           f"     generated by studies/maia_nozzle/nozzle.py from k4geo Nozzle_10deg_v0.xml\n"
           f"     parameters: {nz.to_dict()} -->\n")
    return (hdr + '<gdml>\n' + MATERIALS + "  <solids>\n" + "\n".join(solids)
            + "\n  </solids>\n  <structure>\n" + "\n".join(vols) + "\n" + world
            + "\n  </structure>\n  <setup name=\"Default\" version=\"1.0\">\n"
              "    <world ref=\"World\"/>\n  </setup>\n</gdml>\n")


def write(nz: Nozzle, path) -> Path:
    path = Path(path)
    path.write_text(gdml(nz))
    return path


if __name__ == "__main__":
    import sys
    check_reference()
    nz = Nozzle()
    print(f"k4geo reference reproduced; W volume per nozzle {nz.tungsten_volume_l():.1f} l, "
          f"acceptance cut {nz.acceptance_deg():.2f} deg")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "nozzle_k4geo.gdml"
    write(nz, out)
    print("wrote", out)
