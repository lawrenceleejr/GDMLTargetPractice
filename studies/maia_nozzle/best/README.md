# Best MAIA nozzle so far: n10y (22c's bore with a blunt tip)

Drop-in files for `k4geo/MuColl/MAIA/compact/MAIA_v0`, same 10 degree outer cone:

1. copy `Nozzle_10deg_opt.xml` and `Beampipe_opt.xml` next to `MAIA_v0.xml`;
2. in `MAIA_v0.xml` include them instead of `Nozzle_10deg_v0.xml` and `Beampipe_o1_v01_02.xml`.

Use both: the tip starts at 24.3 cm instead of 6 cm, in a flat face 1 cm thick, so the pipe is closed by a
1 mm beryllium cone and the beam volume follows the new bore. Inside |z| = 2 m the
core has a new bore: an open front, a neck and three rings with pockets between. All
tungsten is k4geo's own machinable alloy (95% W, 3.5% Ni, 1.5% Cu, 18.0 g/cm3); pure tungsten is
not used. Liner, cladding and everything beyond 2 m are unchanged.

22c had a thin lip along the cone in front of the funnel. It was a rule of the search, not
something the search found, and it does nothing measurable: without it the hits (mean of the
three columns) change by a factor 1.15 +- 0.25 at 10 degrees and 0.84 +- 0.07 at 6 degrees.

Hits relative to the k4geo default. The first row is this shape; the other two were measured
on 22c, with the lip, and are being repeated:

| | tracker | ECAL photons > 0.5 MeV | ECAL, in time |
|---|---|---|---|
| fast simulation, standard physics | 0.116 ± 0.038 | 0.020 ± 0.004 | 0.018 ± 0.006 |
| 22c, fast simulation, FTFP_BERT_HP | 0.072 ± 0.022 | 0.017 ± 0.002 | 0.013 ± 0.002 |
| 22c, electrons never used in the search | 0.089 ± 0.026 | 0.028 ± 0.003 | 0.023 ± 0.003 |

Weight, both nozzles: 58.22 t against 58.26 t (-0.04 t, -0.1%). Tungsten cost, estimated at
300 $/kg (180 to 500): 17.1 M$, unchanged (-0.01 M$). `mass_cost.py` has the basis.

`nozzle_opt.gdml` is the geometry simulated here; `best.json` has all digits of the bore.
Made by `python3 export_best.py n10y`, which reads the XML back and compares it with the
simulated shape. Also loaded in DD4hep 1.39 with MAIA_v0's own includes for nozzle and
pipe (the other detectors left out): no overlaps at 10 nm, and the right material on both
sides of the bore wall at 157,160 points.

`6deg/nozzle_opt.gdml` is the same bore in a 6 degree cone (|eta| 2.95 instead of 2.44), GDML only:
0.66 ± 0.10 of k4geo's tracker hits, 0.22 ± 0.01 of its ECAL photons, 0.067 ± 0.008 of those in time
(fast simulation), 54.62 t (-6.2%), about 1.1 M$ less tungsten at 300 $/kg.
