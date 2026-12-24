# Best MAIA nozzle so far: 22c

Drop-in files for `k4geo/MuColl/MAIA/compact/MAIA_v0`, same 10 degree outer cone:

1. copy `Nozzle_10deg_opt.xml` and `Beampipe_opt.xml` next to `MAIA_v0.xml`;
2. in `MAIA_v0.xml` include them instead of `Nozzle_10deg_v0.xml` and `Beampipe_o1_v01_02.xml`.

Use both: the tip starts at 20 cm instead of 6 cm, so the pipe is closed by a
1 mm beryllium cone and the beam volume follows the new bore. Inside |z| = 2 m the
core has a new bore: an open front, a neck and three rings with pockets between. All
tungsten is k4geo's own machinable alloy (95% W, 3.5% Ni, 1.5% Cu, 18.0 g/cm3); pure tungsten is
not used. Liner, cladding and everything beyond 2 m are unchanged.

Hits relative to the k4geo default:

| | tracker | ECAL photons > 0.5 MeV | ECAL, in time |
|---|---|---|---|
| fast simulation, standard physics | 0.090 ± 0.017 | 0.019 ± 0.001 | 0.017 ± 0.002 |
| fast simulation, FTFP_BERT_HP | 0.072 ± 0.022 | 0.017 ± 0.002 | 0.013 ± 0.002 |
| electrons never used in the search | 0.089 ± 0.026 | 0.028 ± 0.003 | 0.023 ± 0.003 |

Weight, both nozzles: 58.22 t against 58.26 t (-0.04 t, -0.1%). Tungsten cost, estimated at
300 $/kg (180 to 500): 17.1 M$, unchanged (-0.01 M$). `mass_cost.py` has the basis.

`nozzle_opt.gdml` is the geometry simulated here; `best.json` has all digits of the bore.
Made by `python3 export_best.py 22c`, which reads the XML back and compares it with the
simulated shape. Also loaded in DD4hep 1.39 with MAIA_v0's own includes for nozzle and
pipe (the other detectors left out): no overlaps at 10 nm, and the right material on both
sides of the bore wall at 157,132 points.
