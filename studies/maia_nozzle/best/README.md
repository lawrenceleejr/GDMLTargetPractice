# The MAIA nozzles

All use k4geo's own machinable alloy (95% W, 3.5% Ni, 1.5% Cu, 18.0 g/cm3); none uses pure tungsten.

They share one hole. A blunt tip starts about 33 cm from the collision point instead of 6 cm, and the straight beam
pipe runs into its flat face. The hole narrows as a funnel to 8.0 mm at 44 cm and as a neck to 3.9 mm at 61.6 cm. Then
come three rings, as tight as k4geo's hole, at 75-110, 139-149 and 172-195 cm, with wider pockets between them.
Everything beyond 2 m along the hole is k4geo's.

| | 10°, `n10py35i` (this folder) | 8°, `p8py25i_25_1_62_300_r` (`8deg/`) | 6°, `n6y35i` (`6deg/`), an option |
|---|---|---|---|
| \|eta\| | 2.44, as k4geo | 2.66 | 2.95 |
| tip face | 32.6 cm, 3.5 cm of tungsten | 33.1 cm, 2.5 cm | 42.6 cm, 3.5 cm |
| pocket radius | 9 mm | 9 mm | 16.5 mm |
| borated polyethylene | k4geo's | from 62 cm, a quarter of the wall, under 1 cm of alloy; joins k4geo's between 2 and 3 m | k4geo's |
| weight, both nozzles | 58.22 t (-0.1%) | 57.16 t (-1.9%) | 54.61 t (-6.3%) |
| tungsten cost at 300 $/kg (180 to 500) | same | -0.33 M$ (-0.20 to -0.56) | -1.08 M$ (-0.65 to -1.80) |
| files | XML and GDML | GDML | GDML |

Relative to the k4geo default with real borated polyethylene, on hard electrons never used to choose a shape (fast
simulation, `POOL_N=0 python3 poly.py unseen std|hp k4geo_r ...`):

| | 10°, standard | 10°, HP | 8°, standard | 8°, HP | 6°, standard | 6°, HP |
|---|---|---|---|---|---|---|
| tracker hits within 1 ns | 0.089 ± 0.020 | 0.21 ± 0.12 | 0.41 ± 0.07 | 0.38 ± 0.06 | 1.00 ± 0.16 | 0.95 ± 0.13 |
| ECAL photons > 0.5 MeV | 0.026 ± 0.004 | 0.028 ± 0.002 | 0.094 ± 0.009 | 0.10 ± 0.01 | 0.24 ± 0.03 | 0.24 ± 0.02 |
| photons into the detector | 0.22 ± 0.02 | 0.24 ± 0.02 | 0.91 ± 0.09 | 0.77 ± 0.07 | 1.49 ± 0.11 | 1.44 ± 0.10 |
| neutron damage (1 MeV eq.) | 1.11 ± 0.07 | 1.11 ± 0.06 | 1.26 ± 0.10 | 0.88 ± 0.06 | 3.14 ± 0.13 | 2.18 ± 0.11 |
| energy into the detector | 0.66 ± 0.06 | 0.72 ± 0.07 | 1.35 ± 0.11 | 1.11 ± 0.12 | 1.81 ± 0.10 | 1.65 ± 0.14 |

One electron of 3122 makes a third of the 10° tracker hits with HP. Hits stay far below the default at 10° and 8°.
Neutron damage is about 11% above it at 10°; at 8° it depends on the physics model. 6° has the default's tracker hits
and two to three times its neutron damage.

Full simulation of every particle (2000 muon decays, standard physics, `python3 poly.py full <name>`), relative to k4geo:

| | 10° | 8° | 6° |
|---|---|---|---|
| tracker hits | 0.10 ± 0.02 | 0.38 ± 0.07 | 0.78 ± 0.11 |
| ECAL photons | 0.022 ± 0.003 | 0.071 ± 0.011 | 0.18 ± 0.02 |
| photons into the detector | 0.20 ± 0.02 | 0.74 ± 0.09 | 1.07 ± 0.10 |
| neutrons into the detector | 0.98 ± 0.14 | 0.78 ± 0.11 | 2.11 ± 0.33 |
| neutron damage | 0.82 ± 0.17 | 0.73 ± 0.14 | 2.13 ± 0.46 |
| energy into the detector | 0.57 ± 0.12 | 0.83 ± 0.14 | 1.36 ± 0.29 |

It agrees with the fast scans on hits. Neutron damage and energy rest on a few rare events here; the fast scans above use
more electrons, so read those rows as "about the default" at 10° and 8°. Photons above 20 MeV are 3 to 4 times more
frequent than with k4geo (about 0.1 per decay against 0.025; 51 and 70 simulated events at 10° and 8°, 27 with k4geo). They fly at
2 to 5° to the beam, cross the innermost vertex region, and about 80% (10°) and 60% (8°) end in the opposite nozzle.

Why it works: spray that crosses the collision point lands on k4geo's thin tip, behind 2 cm of tungsten; without that
tip it lands behind 7 to 10 cm. Why the rings help (`why_rings.py`, `results/why_rings.json`): in a smooth hole the
spray stays high until 1 m from the collision point. With rings it spreads into each pocket and falls about tenfold
before the next ring, whose front face makes new spray that the rest of the ring absorbs; 0.74 ± 0.05 of the particles
are left at the collision point. Rings / smooth hole, electron by electron (`paired.py`, mean of the three hit counts):
0.65 ± 0.07 at 8° (HP), 0.77 ± 0.15 at 10° (HP; the smooth one also had a thinner tip), 0.69 ± 0.08 at 6° (standard).
They cost 8 to 13% more neutron damage.

## Use in k4geo (10 degrees)

1. copy `Nozzle_10deg_opt.xml` and `Beampipe_opt.xml` next to `MAIA_v0.xml`;
2. in `MAIA_v0.xml` include them instead of `Nozzle_10deg_v0.xml` and `Beampipe_o1_v01_02.xml`.

Use both: the pipe runs on to the shorter tip and the beam volume follows the new hole. Loaded in DD4hep with
MAIA_v0's own includes for nozzle and pipe (the other detectors left out): no overlaps, and the right material on both
sides of the wall at 156,956 points.

Note on the polyethylene: k4geo's `BCH2` material holds the atom ratios of BCH2 as mass fractions, 50% hydrogen by mass
where borated polyethylene has about 13%. The XML uses k4geo's material by name and inherits that; the GDML files here
have the real composition (density 1.0 g/cm3, 10% boron).

Made by `python3 export_best.py n10py35i` (which reads the XML back and compares it with the simulated shape),
`python3 poly.py export p8py25i_25_1_62_300_r` and `python3 poly.py export n6y35i_r`.
