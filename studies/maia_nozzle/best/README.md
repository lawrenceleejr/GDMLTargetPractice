# Optimised MAIA nozzle

Drop-in files for `k4geo/MuColl/MAIA/compact/MAIA_v0`, same 10 degree outer cone:

1. copy `Nozzle_10deg_opt.xml` and `Beampipe_opt.xml` next to `MAIA_v0.xml`;
2. in `MAIA_v0.xml` include them instead of `Nozzle_10deg_v0.xml` and `Beampipe_o1_v01_02.xml`.

Use both: the tip starts at 15 cm instead of 6 cm, so the pipe is closed by a
1 mm beryllium cone and the beam volume follows the new bore. Only the tungsten
core inside |z| = 2 m differs from k4geo; liner, cladding and the rest are unchanged.

`nozzle_opt.gdml` is the geometry simulated here; `best.json` has the parameters.
Made by `python3 export_best.py <shape>`, which reads the XML back and compares it
with the simulated shape. Also loaded in DD4hep 1.39 with MAIA_v0's own includes for
nozzle and pipe (the other detectors left out): no overlaps at 10 nm, and the right material on
both sides of the bore wall at 157508 points.
