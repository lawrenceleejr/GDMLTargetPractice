# Best MAIA nozzle so far: 22cp

Drop-in files for `k4geo/MuColl/MAIA/compact/MAIA_v0`, same 10 degree outer cone:

1. copy `Nozzle_10deg_opt.xml` and `Beampipe_opt.xml` next to `MAIA_v0.xml`;
2. in `MAIA_v0.xml` include them instead of `Nozzle_10deg_v0.xml` and `Beampipe_o1_v01_02.xml`.

Use both: the tip starts at 20 cm instead of 6 cm, so the pipe is closed by a
1 mm beryllium cone and the beam volume follows the new bore. Inside |z| = 2 m the
core has a new bore (an open front, a neck and three rings with pockets between) and
is pure tungsten (k4geo's "Tungsten") instead of the alloy. That adds about 114 kg, 0.4%
of a nozzle. Liner, cladding and everything beyond 2 m are unchanged.

`alloy/` is the same bore in k4geo's own tungsten alloy, for easier machining. Pure tungsten
has 0.64 ± 0.08 of its hits (tracker, ECAL and ECAL in time, geometric mean) in standard
physics, but 0.86 ± 0.15 with FTFP_BERT_HP, so the alloy may give up little. It was not run
through the full simulation.

Hits relative to the k4geo default, full simulation of 2000 decays:

| tracker | ECAL photons > 0.5 MeV | ECAL, in time | all photons | neutrons |
|---|---|---|---|---|
| 0.076 ± 0.023 | 0.015 ± 0.002 | 0.016 ± 0.003 | 0.16 ± 0.01 | 1.10 ± 0.06 |

`nozzle_opt.gdml` is the geometry simulated here; `best.json` has all digits of the bore.
Made by `python3 export_best.py 22cp` (and `22c alloy`), which reads the XML back and
compares it with the simulated shape. Also loaded in DD4hep 1.39 with MAIA_v0's own
includes for nozzle and pipe (the other detectors left out): no overlaps at 10 nm, and
the right material on both sides of the bore wall at 157,132 points, for both versions.
