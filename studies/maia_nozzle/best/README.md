# The two MAIA nozzles

Both use k4geo's own machinable alloy (95% W, 3.5% Ni, 1.5% Cu, 18.0 g/cm3); neither uses pure tungsten.

**10 degrees, `n10uy`** (this folder): k4geo's nozzle with three changes to its front end, and a plain hole.
It starts at 24.3 cm instead of 6 cm, in a flat face 1 cm thick; the hole opens in a funnel (32.2 mm at the
tip, 8.0 mm at 44 cm); and it narrows to 3.9 mm at 61.6 cm, 0.4 mm tighter than the default. From there on
the hole follows k4geo's to within half a millimetre. Outer cone, liner, cladding and everything beyond 2 m are k4geo's.

**8 degrees, `p8p_25_1_62_r`** (`8deg/`, GDML only): |eta| 2.66 instead of 2.44. Same funnel and neck, starting at
27.4 cm, then three rings with pockets 9 mm in radius, and borated polyethylene from 62 cm on: a quarter of the wall
outside the pockets, under 1 cm of alloy. Its layers have a kink at 2 to 2.2 m where they join k4geo's; smooth it
before anyone builds it.

Relative to the k4geo default, everything with real borated polyethylene:

| | 10°, full simulation | 10°, fast, HP physics | 8°, full simulation | 8°, fast, HP physics |
|---|---|---|---|---|
| tracker hits within 1 ns | 0.147 ± 0.024 | 0.090 ± 0.024 | 0.346 ± 0.063 | 0.18 ± 0.05 |
| ECAL photons > 0.5 MeV | 0.028 ± 0.003 | 0.027 ± 0.004 | 0.066 ± 0.009 | 0.074 ± 0.010 |
| photons into the detector | 0.191 ± 0.018 | 0.16 ± 0.01 | 0.75 ± 0.12 | 0.46 ± 0.04 |
| neutron damage (1 MeV eq.) | 0.67 ± 0.13 | 0.81 ± 0.08 | 1.04 ± 0.34 | 0.72 ± 0.07 |
| energy into the detector | 0.58 ± 0.11 | 0.60 ± 0.08 | 1.18 ± 0.39 | 0.74 ± 0.09 |
| weight, both nozzles | 58.24 t (-0.02 t) | | 56.93 t (-2.3%) | |
| tungsten cost at 300 $/kg | same | | -0.4 M$ | |

The full simulation uses standard physics; its neutron and energy numbers rest on a few rare events.
The HP columns use the electrons that also guided the choice of shape. On hard electrons never used for that (fast
simulation, `python3 poly.py unseen std|hp ...`):

| unseen electrons | 10°, standard | 10°, HP | 8°, standard | 8°, HP |
|---|---|---|---|---|
| tracker hits within 1 ns | 0.14 ± 0.03 | 0.12 ± 0.02 | 0.42 ± 0.08 | 0.49 ± 0.14 |
| ECAL photons > 0.5 MeV | 0.038 ± 0.004 | 0.036 ± 0.004 | 0.095 ± 0.009 | 0.107 ± 0.011 |
| neutron damage (1 MeV eq.) | 1.05 ± 0.06 | 1.06 ± 0.06 | 1.15 ± 0.05 | 0.88 ± 0.05 |
| energy into the detector | 0.72 ± 0.05 | 0.82 ± 0.09 | 1.24 ± 0.08 | 1.11 ± 0.10 |

So hits stay far below the default for both; neutron damage and energy are comparable to it, not clearly lower. The
6 degree option has not been run on the unseen electrons.

**6 degrees** (`6deg/`, `n6y`, GDML only) reaches |eta| 2.95 and stays below the default in hits, but with HP physics it
has 2.04 ± 0.22 times the neutron damage and 1.28 ± 0.15 times the energy. 54.62 t (-6.2%), -1.1 M$.

Why it works: k4geo's thin tip is where spray from the other side lands, behind 2 cm of tungsten. Changing k4geo one
step at a time (fast, standard physics): shorter tip 0.42 ± 0.03 of the ECAL photons, with the funnel 0.068 ± 0.007, with
the tighter neck 0.035 ± 0.004. The rings and pockets of earlier versions gain little at 10 degrees; at 8 degrees filling
them in raises tracker hits about three times.

## Use in k4geo (10 degrees)

1. copy `Nozzle_10deg_opt.xml` and `Beampipe_opt.xml` next to `MAIA_v0.xml`;
2. in `MAIA_v0.xml` include them instead of `Nozzle_10deg_v0.xml` and `Beampipe_o1_v01_02.xml`.

Use both: the pipe is closed by a 1 mm beryllium cone and the beam volume follows the new hole. Loaded in DD4hep with
MAIA_v0's own includes for nozzle and pipe (the other detectors left out): no overlaps, and the right material on both
sides of the wall at 157,840 points.

Note on the polyethylene: k4geo's `BCH2` material holds the atom ratios of BCH2 as mass fractions, 50% hydrogen by mass
where borated polyethylene has about 13%. The XML uses k4geo's material by name and inherits that; the GDML files here
have the real composition (density 1.0 g/cm3, 10% boron). 6deg/ still has k4geo's.

Made by `python3 export_best.py n10uy` (which reads the XML back and compares it with the simulated shape),
`python3 poly.py export p8p_25_1_62_r` and `python3 narrow.py export n6y`.
