"""The 10 TeV interaction region upstream of the nozzle, with its tungsten.

What stands between the long straight and the nozzle, from three sources:

* tungsten liners, end masks, coils and yokes: read off the magnet prototypes
  parked in gdml/mucoll_mdi_lattice_v0p8.gdml (lattice v0.8, FLUKA export).
  The file does not place them on the beam line, and holds no fields;
* gradients: the published IR magnet table (IMCC; Caiffi and Mariotto, CERN
  indico 1455029), whose apertures are those prototypes' coil bores;
* order, 30 cm gaps, the dipole chicane and the 92 m straight: the MAD-X twiss
  table of the v0.9 region shipped with MINT (github.com/jchoi55/MINT,
  twiss_IR_v09.outx).

`check()` shows the three agree: the 5 sigma envelope computed from the
gradients follows the liner bores read from the GDML.

s = distance upstream of the IP [m]; z = -s; the incoming mu- moves along +z.
Bores are cones, given at the end facing the IP and at the far end [cm].
"""
import math

import numpy as np

import ff_optics as fo

GAP = 0.3                  # m between magnets
T_MASK = 0.05              # m: tungsten end mask on both ends of each magnet
T_VAC, T_COLD, T_INS = 1.05, 0.30, 0.05     # cm: insulation gap, cold bore, kapton
T_COIL, R_YOKE = 5.0, 30.0                  # cm
#      name    L [m]  T/m or T   bore at IP end, far end [cm]  coil inner radius [cm]
QUADS = [("IQF1", 3.0, -302.2, 1.76, 3.03, 7.0),
         ("IQF1A", 3.0, -241.8, 2.94, 4.65, 8.6),
         ("IQF1B", 2.0, -205.1, 4.52, 6.27, 10.2),
         ("IQD1a", 9.0, 115.4, 6.15, 10.54, 14.5),
         ("IQD1b", 9.0, 115.4, 10.49, 8.98, 14.5),
         ("IQF2a", 6.0, -85.2, 8.99, 9.30, 13.3),
         ("IQF2b", 6.0, -85.2, 9.28, 10.01, 14.0)]
DIPOLES = [("IB3", 6.0, 8.06, 10.0, 10.0, 16.0),
           ("IB1", 10.0, -9.67, 10.0, 10.0, 16.0),
           ("IB2", 6.0, 8.06, 10.0, 10.0, 16.0)]
L_STRAIGHT = 92.254        # m, field free, upstream of the chicane
BORE_STRAIGHT, LINER_STRAIGHT = 10.0, 4.5   # cm (not in the GDML: the dipoles' values)


class Magnet:
    def __init__(self, name, L, strength, r0, r1, coil, s0, kind):
        self.name, self.length, self.strength, self.kind = name, L, strength, kind
        self.r0, self.r1, self.coil, self.s0, self.s1 = r0, r1, coil, s0, s0 + L
        self.gradient = strength if kind == "quad" else 0.0
        self.x_cm = 0.0            # transverse offset of the magnet (chicane)


class Region(fo.FinalFocus):
    def build(self):
        s, self.quads, self.dipoles = fo.L_STAR, [], []
        for spec, kind, out in ((QUADS, "quad", self.quads), (DIPOLES, "dipole", self.dipoles)):
            for name, L, g, r0, r1, coil in spec:
                out.append(Magnet(name, L, g, r0, r1, coil, s, kind))
                s += L + GAP
        # the chicane closes exactly: scale the middle dipole to cancel the outer two
        b3, b1, b2 = self.dipoles
        b1.strength = -(b3.strength * b3.length + b2.strength * b2.length) / b1.length
        self.s_straight = (s, s + L_STRAIGHT)
        for m in self.dipoles:
            m.x_cm = 100 * float(np.mean([self.orbit(x)[0] for x in np.linspace(m.s0, m.s1, 21)]))
        return self

    def solve(self):
        return self.build()

    @property
    def s_end(self):
        return self.s_straight[1]

    @property
    def magnets(self):
        return self.quads + self.dipoles

    def orbit(self, s):
        """Reference orbit (x [m], dx/dz) of the 5 TeV muon in the chicane."""
        x = a = 0.0
        for m in reversed(self.dipoles):               # in the order the beam meets them
            if s >= m.s1:
                break
            lz = m.s1 - max(s, m.s0)
            k = m.strength / fo.BRHO_MU                # mu- along +z, B = +y -> +x
            x, a = x + a * lz + 0.5 * k * lz * lz, a + k * lz
            nxt = max([q.s1 for q in self.dipoles if q.s1 < m.s0] + [s])
            if s < m.s0:
                x += a * (m.s0 - max(nxt, s))
        return x, a


def region():
    return Region().build()


def decay_electrons(ir, n, s_min, s_max, rng):
    ev = fo.decay_electrons(ir, n, s_min, s_max, rng)
    for i, s in enumerate(ev["s"]):
        x, a = ir.orbit(s)
        ev["x"][i] += 1e3 * x
        ev["px"][i] += a * ev["pz"][i]
    return ev


def check():
    ir = region()
    print(f"{'magnet':7s} {'s [m]':>13s} {'5 sigma, liner bore at the IP end / far end [mm]':>50s}")
    worst = 0.0
    for m in ir.quads:
        five = [5e3 * math.sqrt(fo.EPS * max(ir.twiss(s, p)[0] for p in "xy")) for s in (m.s0, m.s1)]
        print(f"{m.name:7s} {m.s0:6.1f}-{m.s1:5.1f} {five[0]:12.1f} / {10 * m.r0:5.1f} "
              f"{five[1]:12.1f} / {10 * m.r1:5.1f}")
        worst = max(worst, abs(five[0] - 10 * m.r0), abs(five[1] - 10 * m.r1))
    print(f"largest difference {worst:.1f} mm")
    s0, s1 = ir.s_straight
    print("chicane:", [(m.name, round(m.s0, 1), round(m.strength, 2), f"x {10 * m.x_cm:.1f} mm")
                       for m in ir.dipoles], "orbit after it [m, rad]:", ir.orbit(6.0))
    print(f"straight {s0:.1f}-{s1:.1f} m; 5 sigma there "
          + " ".join(f"{5e3 * math.sqrt(fo.EPS * max(ir.twiss(s, p)[0] for p in 'xy')):.0f}"
                     for s in (s0, 0.5 * (s0 + s1), s1)) + " mm")
    return worst


if __name__ == "__main__":
    check()
