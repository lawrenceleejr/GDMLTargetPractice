# Optimising the MAIA nozzle against final-focus decay electrons

A GDMLTargetPractice study. The question: muons of the incoming 5 TeV beam
decay in and before the final focus; their electrons, and the synchrotron
photons the final-focus quadrupoles strip off them, are driven into the
tungsten nozzles. **Which nozzle shape stops that flux with the least radiated
into the detector?**

The nozzle under study is the MAIA nozzle from
[key4hep/k4geo](https://github.com/key4hep/k4geo),
`MuColl/MAIA/compact/MAIA_v0/Nozzle_10deg_v0.xml` (used by MAIA_v0 and
MAIA_v1), vendored in `k4geo/` with the commit in `k4geo/PROVENANCE`.

## Current best: a plain-hole 10° nozzle, and an 8° one (`best/`)

Everything from "Results" on is the earlier part of the study, with a simpler source and
looser goals. There are now two chosen nozzles, both in k4geo's machinable tungsten alloy (**pure
tungsten is ruled out**); `best/README.md` has their shapes, all numbers and the files.

Relative to the k4geo default:

| | 10°, `n10uy` | 8°, `p8p_25_1_62_r` | 6°, `n6y` |
|---|---|---|---|
| detector reach | \|eta\| 2.44 | 2.66 | 2.95 |
| tracker hits, HP physics | 0.090 ± 0.024 | 0.18 ± 0.05 | 0.67 ± 0.17 |
| ECAL photons above 0.5 MeV, HP physics | 0.027 ± 0.004 | 0.074 ± 0.010 | 0.20 ± 0.02 |
| neutron damage in silicon, HP physics | 0.81 ± 0.08 | 0.72 ± 0.07 | **2.04 ± 0.22** |
| energy into the detector, HP physics | 0.60 ± 0.08 | 0.74 ± 0.09 | 1.28 ± 0.15 |
| weight, both nozzles | 58.24 t (same) | 56.93 t (-2.3%) | 54.62 t (-6.2%) |
| estimated cost at 300 $/kg | same | -0.4 M$ | -1.1 M$ |

These use the electrons that also guided the choice. On electrons never used for it, with HP, hits
stay low (tracker 0.12 ± 0.02 and 0.49 ± 0.14, ECAL 0.036 ± 0.004 and 0.107 ± 0.011 at 10° and 8°)
but neutron damage is 1.06 ± 0.06 and 0.88 ± 0.05 and energy 0.82 ± 0.09 and 1.11 ± 0.10: comparable
to the default, not clearly lower. 6° was not run on them.

The gain comes from the front end: k4geo's thin tip, where spray from the other side lands, is cut
back to 24 cm and the hole opens in a funnel, so the spray lands at 44 to 62 cm behind 7 to 10 cm of
tungsten. The rings and pockets that the search found (shape 22c, `n10y`) add little at 10° and
were filled in; at 8° shallow ones stay. 6° meets the hit targets but not the neutron one.

How it was found: `collimate_bo.py` (neck), `hotspots.py` and `features.py` (rings), `search.py`
(12 parameters), `round4.py` (third ring, linings). Checks: `winner.py full`,
`lattice_check.py`, `hard_photons.py`. Files: `export_best.py`. Weight and cost of any design:
`mass_cost.py`; every comparison states both. Narrower cones: `narrow.py`; polyethylene layers, HP physics and
neutron damage: `poly.py`; where the leaks emerge: `where_out.py`, `overlay.py`. Not simulated:
electron pairs from the collisions, and the detector itself.

## Results

**In short.** Two searches, at fixed acceptance (the k4geo 10° outer line):

* **One knob at a time** (20 hand-made variants, full simulation): every
  change to the k4geo bore made things worse, by ×1.4 to ×13 in photons, and
  the only gain that survived a held-out test was starting the tip at 10 cm
  (≈ −5% photons). Within those families k4geo is a sharp optimum.
* **A continuous search** over the tip shape (7 parameters, 44 staged
  simulations, a Gaussian-process surrogate with Bayesian optimisation)
  found a **different topology that the families did not contain**: a later
  tip with a wide funnel mouth, a 4.5–5.5 mm throat at 30–50 cm, and a pocket
  behind it ending on the k4geo waist at 1 m. On **fresh decays with the full,
  unstaged simulation**, the best shape found (e030, the 15 mm pocket) radiates
  **0.55 ± 0.04 of k4geo's photons, 0.73 ± 0.05 of its
  neutrons and 0.79 ± 0.05 of its energy** into the detector. The
  more conservative robust optimum gives 0.66 ± 0.05,
  0.76 ± 0.05 and 0.90 ± 0.05.

The surrogate also shows *why*. The loss is a cliff in the throat radius:
below about 4 mm the throat reaches into the hard core of flux and the
photons multiply. The robust optimum keeps about 1 mm of margin.

### What arrives at the nozzle

Per muon decay in the triplet (s = 6–40 m), 99% send something to the plane
at z = −6 m. On average that is the degraded electron (1.3 TeV of the 1.75
TeV it started with) and **≈ 530 synchrotron photons carrying 220 GeV**. The
photons' median energy is 3 MeV, 1% are above 9 GeV, and the hardest reach
330 GeV (`figures/source_spectra.pdf`). Decays inside the bore (s < 6 m) send their
electron, which sits inside the 5σ envelope, straight through both bores. They
contribute nothing measurable to the leak.

Of the 1.56 TeV per decay that reaches the nozzle region, 54% is absorbed in
the nozzles. Nearly all the rest is the hard core flying out of the far end
along the beam line. **144 ± 14 MeV per decay enters the detector**: 36
photons (median 1 MeV), 13 neutrons (median 0.1 MeV) and 1.5 e±. Scaled to
2.3 × 10⁶ decays per bunch crossing per beam, that is ~1.7 × 10⁸ photons and
~6 × 10⁷ neutrons per crossing from the two beams. That is the order of
magnitude of the published MAIA beam-induced background (from the final-focus
decays alone, and with this simplified source).

### Where k4geo leaks, and why the bore is what it is

The k4geo nozzle, averaged over both seeds, per decay:

| nozzle | enters the detector through | MeV | photons | neutrons |
|---|---|---|---|---|
| upstream | beam pipe, \|z\| < 14 cm | 8 | 3.3 | 0.0 |
| upstream | tip cone, 14 cm – 1 m | 21 | 4.6 | 4.0 |
| upstream | cladding, \|z\| > 1 m | 40 | 1.7 | 2.2 |
| downstream | beam pipe, \|z\| < 14 cm | 40 | 14.9 | 0.1 |
| downstream | tip cone, 14 cm – 1 m | 33 | 11.5 | 6.6 |
| downstream | cladding, \|z\| > 1 m | 3 | 0.1 | 0.4 |

Three quarters of the photons enter within 1 m of the IP on the
**downstream** side. A probe plane at the IP (`probe.py`, 300 events) shows
what crosses it per decay:

* a **hard core**: 90% of the energy inside r < 3.6 mm and θ < 1.8 mrad, the
  flux that squeezed through the upstream 3 mm waist;
* a **soft spray**: most of the ~33 photons, at a median of 6 mrad and up to
  300 mrad, coming out of the upstream nozzle's mouth.

The downstream nozzle's converging bore (6 mm at z = 15 cm down to 3 mm at
1 m) meets the edge of the hard core head-on, so its showers develop inside
the tungsten. The spray's wide-angle part goes out through the beam pipe.

The bore variants fail for exactly these reasons:

* **Narrow the bore behind the tip** (3 mm), or **add a lip** at the mouth
  (4–5 mm): the hard core now strikes material at the IP. Photons ×2.4–7.
* **Widen it** (9, 12 mm): the converging cone gets steeper, which helps a
  little, but the mouth widens the spray's exit onto the beam pipe. Photons
  ×3–6.
* **Move the waist away from the IP** (a cylindrical bore R = 4.5, 6 or 9 mm
  that joins the 5σ line at 1.5, 2 or 3 m): the flux now meets a cylinder at
  grazing incidence, the shower half-forms in vacuum, and the albedo streams
  out of the mouth. Photons ×4–13. R = 9 mm halves the neutrons, but the
  photons rise sixfold.

The k4geo bore — a knife-edge mouth, 6 mm at 15 cm, the 3 mm waist at 1 m on
the 5σ line, then the 5σ line out to 5.95 m — sits at the balance point of
these effects *among these families*. The continuous search below finds a
shape outside them that beats it: a throat further in, and a pocket.

### The scan

All against the seed-averaged k4geo reference, 1200 source events, ±1σ
event-bootstrap errors (the seed control says to read energy and neutron
errors as roughly twice this):

| variant | hidden angle [deg] | W per nozzle [l] | energy | photons | neutrons |
|---|---|---|---|---|---|
| k4geo, other Geant4 seed | 10.0 | 1584 | 0.89 ± 0.05 | 0.97 ± 0.02 | 0.91 ± 0.05 |
| bore 3 mm at z=15 cm | 10.0 | 1584 | 5.08 ± 2.41 | 7.11 ± 3.06 | 1.30 ± 0.11 |
| bore 9 mm at z=15 cm | 10.0 | 1584 | 2.10 ± 0.20 | 3.09 ± 0.16 | 0.93 ± 0.12 |
| bore 12 mm at z=15 cm | 10.0 | 1584 | 5.46 ± 0.46 | 5.97 ± 0.40 | 0.85 ± 0.09 |
| lip: mouth 4 mm, z = 6-10 cm | 10.0 | 1584 | 2.13 ± 0.22 | 2.67 ± 0.23 | 0.96 ± 0.08 |
| lip: mouth 5 mm, z = 6-10 cm | 10.0 | 1584 | 2.14 ± 0.37 | 2.37 ± 0.22 | 1.03 ± 0.18 |
| lip: mouth 7 mm, z = 6-10 cm | 10.0 | 1584 | 1.08 ± 0.08 | 1.39 ± 0.04 | 0.89 ± 0.07 |
| waist from z=50 cm | 10.0 | 1584 | 1.06 ± 0.26 | 1.49 ± 0.49 | 1.19 ± 0.10 |
| cylindrical bore R = 4.5 mm to z = 150 cm | 10.0 | 1584 | 2.37 ± 0.54 | 3.78 ± 1.03 | 1.12 ± 0.17 |
| cylindrical bore R = 6 mm to z = 200 cm | 10.0 | 1584 | 9.45 ± 2.62 | 13.18 ± 3.77 | 1.00 ± 0.20 |
| cylindrical bore R = 9 mm to z = 301 cm | 10.0 | 1583 | 3.89 ± 1.12 | 5.73 ± 1.71 | 0.47 ± 0.11 |
| tip at z=4 cm | 10.0 | 1584 | 1.40 ± 0.10 | 1.87 ± 0.08 | 0.85 ± 0.06 |
| tip at z=10 cm | 10.0 | 1584 | 0.87 ± 0.06 | 1.00 ± 0.03 | 0.87 ± 0.06 |
| tip at z=13 cm | 10.0 | 1584 | 1.01 ± 0.08 | 0.93 ± 0.03 | 0.92 ± 0.07 |
| no BCH2 liner (all W) | 10.0 | 2258 | 0.82 ± 0.06 | 0.97 ± 0.03 | 1.88 ± 0.19 |
| BCH2 liner x2 | 10.0 | 1081 | 0.98 ± 0.07 | 1.06 ± 0.04 | 0.85 ± 0.07 |
| W cladding 8 cm | 10.0 | 1673 | 0.88 ± 0.06 | 1.01 ± 0.05 | 0.95 ± 0.07 |
| tip at 10 cm + BCH2 liner x2 | 10.0 | 1081 | 1.33 ± 0.24 | 1.08 ± 0.04 | 0.97 ± 0.11 |
| tip at 13 cm + BCH2 liner x2 | 10.0 | 1081 | 1.17 ± 0.08 | 1.06 ± 0.04 | 0.86 ± 0.07 |
| outer cone 8 deg | 9.4 | 1455 | 1.15 ± 0.08 | 1.33 ± 0.05 | 1.17 ± 0.09 |
| outer cone 12 deg | 11.8 | 1728 | 0.71 ± 0.05 | 0.80 ± 0.03 | 0.66 ± 0.05 |

Figures: `figures/all_E.pdf`, `all_N_gamma.pdf`, `all_N_neutron.pdf` (dot
plots, with the seed-to-seed band shaded) and `all_acceptance.pdf` (the
cone-angle trade-off).

### Held-out confirmation

The scan's 1200 events picked a candidate. It, and two simpler variants added
after its result, were then run on the other 2293 source events, which no
choice had seen. The reference is k4geo with two seeds on those same events,
which agree to 1.06 ± 0.06 in energy, 1.05 ± 0.05 in photons and
1.03 ± 0.05 in neutrons. Held-out k4geo leaks 125 ± 11 MeV, 34 photons and
11.6 neutrons per decay.

| variant | hidden angle [deg] | W per nozzle [l] | energy | photons | neutrons |
|---|---|---|---|---|---|
| candidate: tip at 10 cm, BCH2 liner x2, 8 cm W cladding (2 seeds) | 10.0 | 1259 | 1.20 ± 0.05 | 1.01 ± 0.03 | 1.08 ± 0.03 |
| tip at 10 cm + 8 cm W cladding (1 seed) | 10.0 | 1673 | 0.99 ± 0.05 | 0.92 ± 0.03 | 1.05 ± 0.04 |
| tip at z = 10 cm (1 seed) | 10.0 | 1584 | 0.94 ± 0.04 | 0.92 ± 0.04 | 1.01 ± 0.03 |

* **The candidate fails** on energy and neutrons. The extra leak comes out
  of the upstream nozzle's outer surface beyond 1 m: 61 MeV per decay against
  35 for k4geo, with neutron energy ×1.40 ± 0.11. Growing the liner inward
  under a thicker cladding cut the tungsten core at z = 2 m from 13.5 cm to
  1.5 cm (`figures/profile_candidate.pdf`). The fast neutrons and hard photons
  of the big upstream showers then reach the surface. The borated
  polyethylene moderates and captures slow neutrons, but it cannot replace the
  tungsten that stops the fast ones.
* **Thicker cladding adds nothing** once the tip has moved (tip + cladding:
  energy 0.99, photons 0.92, neutrons 1.05).
* **Starting the tip at 10 cm** is the survivor: the 4 cm knife edge, under
  1.7 cm thick, simply goes. Photons 0.92 ± 0.04 held out, 0.95 ± 0.03 over
  all events; energy 0.94 and 0.92 ± 0.04; neutrons unchanged. The hidden
  polar angle does not change, because the outer surface stays on the same
  10° line. The open gap between the tips grows from ±6 to ±10 cm, which the
  2.3 cm Be pipe already covers.

`figures/heldout_leak_vs_z.pdf` shows where the candidate's extra energy
enters. `figures/profile_tip_z10.pdf` is the recommended tip against k4geo.


## Smooth optimisation: a surrogate over the space of tip shapes

The scan above moves one knob at a time inside a few hand-made families.
This part treats the tip as a continuous space and lets a Bayesian optimiser
search it. That needs two things the scan did not have: cheap evaluations and
a loss smooth enough for a surrogate to learn.

### Staging: 20× cheaper evaluations (`shape.py`, `staged.py`)

Three quarters of the leak enters the detector within 1 m of the IP, but
most of the CPU goes on the showers of the upstream nozzle beyond 1 m, which
no tip change touches. So the simulation is cut at |z| = 1 m, where the
k4geo outer cone ends and the layered section begins:

* **stage A (once, all 3493 source events):** the layered k4geo blocks
  beyond 1 m, and a vacuum `TipZone` covering everything at |z| < 1 m inside
  the acceptance line. Tracks entering `TipZone` are recorded (HepMC status 1)
  and stopped; tracks entering the `Detector` directly are recorded too
  (status 101), giving a fixed part of every candidate's leak. This needed
  one engine change: `/analysis/exitVolume` now takes a list of volumes.
* **stage B (per candidate):** the same geometry with the candidate's
  tungsten tips in place of `TipZone`, replaying the 3.9 million stage-A
  particles (2572 TeV) from where they crossed. That is ~0.6 s per event per
  core, against ~3 s for the full simulation.

Staged against full simulation on the same 1200 events (ratio of the
variant's effect):

| variant | | energy | photons | neutrons |
|---|---|---|---|---|
| k4geo | staged / full, same events | 0.80 ± 0.08 | 0.99 ± 0.03 | 0.79 ± 0.09 |
| | effect vs k4geo: staged → full | 0.89 → 1.11 | 1.01 → 1.03 | 0.86 → 1.09 |
| bore 9 mm at z = 15 cm | staged / full, same events | 0.96 ± 0.05 | 1.01 ± 0.03 | 0.90 ± 0.09 |
| | effect vs k4geo: staged → full | 2.02 → 2.10 | 3.12 → 3.09 | 0.84 → 0.93 |
| tip at z = 10 cm | staged / full, same events | 1.06 ± 0.04 | 0.99 ± 0.03 | 1.04 ± 0.03 |
| | effect vs k4geo: staged → full | 0.93 → 0.87 | 0.99 → 1.00 | 0.91 → 0.87 |

(The k4geo row compares against the single full run that fluctuated high in
energy; its effect column is relative to the average of both full-simulation
seeds.)

The staged runs reproduce the variant effects within the noise. Photons
agree to 1–2%.

### The shape space (`shape.py`)

Seven parameters per tip, mirrored for the two nozzles: where the tip starts
(4–13 cm), the bore radius at the mouth, and the bore radius at z = 15, 30,
50, 75 and 100 cm. The bore is piecewise linear through these points. The
outer surface stays on the k4geo 10° line, so **the acceptance is the same
for every candidate**. The optimiser works on a unit cube mapped onto shapes
that obey every constraint by construction: every radius at least 3 mm (the
k4geo minimum aperture), at most min(outer − 3 mm, 15 mm), and the mouth no
wider than the outer surface there. k4geo is one point in the space. Where
the bore at 100 cm is wider than 3 mm, the fixed block begins with a step
down to the k4geo waist.

### Loss and surrogate (`bo.py`)

    L = log( mean( N_photon / N_photon(k4geo), N_neutron / N_neutron(k4geo) ) )

These are the photons and neutrons radiated into the detector per decay. A
change of −0.1 is about 10% less. The particle counts reproduce between Geant4
seeds to 1–4% (the k4geo reference and an independent re-run both give 34.8
photons per decay). The leaked *energy* does not: one escaping particle
carried 11% of a 3493-event sample. Energy is therefore reported for every
candidate and checked in the validation, but not optimised on.

* **Surrogate:** a Gaussian process on the unit cube, Matérn 5/2 with one
  lengthscale per parameter. Per-point noise is the seed reproducibility
  (σ = 0.03 in L). Every candidate replays the same events, so the
  event-sampling part of the variance is common to all of them and is not
  noise for the comparison.
* **Squashing:** the GP sees 0.5·tanh(L / 0.5). That is about L itself in the
  region that matters, |L| ≲ 0.3, and it saturates the "cliff" shapes
  (L up to +2: photons ×12). Without it, those points dragged the
  lengthscales around and wasted a batch on three more cliff shapes.
* **Acquisition:** batch Thompson sampling, 4 candidates per batch (one per
  core). Each candidate is the minimum of a joint posterior draw over 2048
  Sobol points plus 512 perturbations of the current best.
* **Budget:** k4geo + 11 Sobol points, then 8 batches of 4. That is 44
  staged evaluations, ~15 min per batch.

### What the surrogate learned

The 12-point initial design found one shape better than k4geo (e010,
L = -0.24). The 32 guided evaluations found 19 more. After the target
squashing went in, 15 of the last 16 beat k4geo. The five best, staged, on
all 3493 events:

| evaluation | photons | neutrons | energy (not in the loss) | L |
|---|---|---|---|---|
| e035 | 0.54 | 0.71 | 0.76 | -0.46 |
| e036 | 0.56 | 0.72 | 0.73 | -0.45 |
| e030 | 0.58 | 0.72 | 0.80 | -0.43 |
| e033 | 0.53 | 0.77 | 0.85 | -0.43 |
| e037 | 0.55 | 0.76 | 0.76 | -0.42 |

Lengthscales (unit cube; small = the loss changes fast across the range):

| parameter | bore at 30 cm | bore at 50 cm | bore at 15 cm | mouth radius | bore at 100 cm | tip start | bore at 75 cm |
|---|---|---|---|---|---|---|---|
| lengthscale | 0.18 | 0.42 | 0.57 | 0.83 | 2.04 | ≥ 20 (flat) | ≥ 20 (flat) |

* **The throat radius at 30 cm is the cliff.** Below about 4 mm the throat
  reaches into the hard core of flux that squeezes through the opposite
  nozzle's waist (r < 3.6 mm at the IP; see the probe above). The showers
  then start at the tip, and photons go ×2–12. One point (e014) is e010's
  near-twin with a 3.0 mm throat instead of 4.2 mm, and has four times the
  photons.
* **Tip start and the bore at 75 cm hardly matter.**
* **The good region is one topology** that none of the hand-made families
  contained:
  1. the tip starts later (11–12 cm instead of 6), with a **wide mouth**
     (17–20 mm) funnelling down over the first few cm;
  2. a **throat of 4.5–5.5 mm at 30–50 cm**, outside the hard core but
     closer to the IP than k4geo's 1 m waist;
  3. behind the throat, a **pocket**. It is either a ~5 mm straight pipe
     (the robust optimum) or a 15 mm cavity (the best evaluated shape,
     e030). Either way it ends on a flat wall at 1 m, where the fixed block
     steps down to the 3 mm waist.

  The physics: the hard core and the spray that pass the opposite nozzle
  are stopped on the throat's converging face and on the wall at 1 m. Both
  lie deep in thick tungsten, and the narrow throat shields the IP from
  their albedo. k4geo's long converging cone instead meets the core at
  grazing angles close to the IP, and its knife-edge mouth sprays the beam
  pipe.

`figures/bo_convergence.pdf`, `bo_sensitivity.pdf`, `bo_slices.pdf` (the
surrogate along the four most influential parameters, through the robust
optimum) and `bo_profile.pdf` (the shapes).

### Choosing a design: robust, not just best

The surrogate minimum sits close to the throat cliff. `bo.py` therefore also
reports a **robust optimum**: the shape that minimises the surrogate's mean
loss when every radius is jittered by σ = 0.5 mm and the tip start by
σ = 1 cm, plus one standard deviation of the surrogate. Those tolerances
stand in for machining, alignment and changing beam conditions.

Robust optimum: tip from z = 11.9 cm; bore 16.7 mm at the mouth,
10.6 mm at 15 cm, 4.7 mm at 30 cm, 4.9 mm at 50 cm,
5.2 mm at 75 cm and 4.6 mm at 100 cm (then the step to 3 mm). The
surrogate predicts a jittered-mean loss of -0.45 and a
90th percentile of -0.32, unsquashed. Its throat is about
1 mm wider than the cliff, so a ±0.5 mm error stays clear of it.

### Validation on fresh decays, full simulation (`validate_bo.py`)

The optimiser saw every event of the source. The chosen shapes were
therefore re-tested on an **independent source** (stage 1 with another
seed, 1700 triplet decays plus the bore decays) with the **full, unstaged**
simulation, against k4geo on the same events:

| fresh decays (1982 events, one seed), full simulation | photons | neutrons | energy | L |
|---|---|---|---|---|
| k4geo | 1 | 1 | 1 | 0 |
| robust optimum | 0.66 ± 0.05 | 0.76 ± 0.05 | 0.90 ± 0.05 | -0.34 |
| best evaluated (e030) | 0.55 ± 0.04 | 0.73 ± 0.05 | 0.79 ± 0.05 | -0.45 |

* **e030 reproduces its staged numbers on independent decays** (staged:
  photons 0.58, neutrons 0.72, energy 0.80). So neither selection bias nor
  the staging approximation is hiding in the gain. The leaked energy, which
  the loss never saw, drops by 21% as well.
* **The robust optimum is good but weaker than the surrogate expected**
  (L = -0.34 measured against about −0.44 predicted). That is the
  usual optimism of a surrogate's own minimum. Under the same
  ±0.5 mm / ±1 cm jitter the surrogate rates e030 as safe too: jittered mean
  L ≈ −0.35, 90th percentile −0.25, never worse than k4geo. e030's throat
  (5.6 mm at 50 cm) is wider than the robust optimum's, which puts it
  further from the cliff.
* **Where the gain comes from** (fresh decays, per decay;
  `figures/fresh_leak_vs_z.pdf`):

  | nozzle | enters the detector through | k4geo: MeV / photons / neutrons | e030: MeV / photons / neutrons |
  |---|---|---|---|
  | upstream | beam pipe, \|z\| < 14 cm | 6 / 2.8 / 0.0 | 2 / 0.4 / 0.0 |
  | upstream | tip cone, 14 cm – 1 m | 10 / 3.7 / 2.3 | 9 / 1.7 / 3.0 |
  | upstream | cladding, \|z\| > 1 m | 38 / 1.5 / 1.8 | 34 / 1.5 / 1.7 |
  | downstream | beam pipe, \|z\| < 14 cm | 33 / 12.1 / 0.1 | 20 / 2.7 / 0.0 |
  | downstream | tip cone, 14 cm – 1 m | 29 / 11.9 / 6.5 | 23 / 11.0 / 2.4 |
  | downstream | cladding, \|z\| > 1 m | 3 / 0.2 / 0.5 | 6 / 0.4 / 1.1 |

  The photons that reach the detector through the beam pipe at the IP fall
  ×4.5 downstream and ×7 upstream. The knife-edge mouth and the cone that
  faced the IP are gone, and the flux is stopped on the throat and the
  pocket wall, far from the IP. Neutrons out of the downstream tip cone fall
  ×2.7. The price is small: a few more neutrons out of the upstream tip cone
  (+0.7) and out of the downstream cladding (+0.6), where the pocket wall at
  1 m now stops part of the core.

## Mass, cost and how far the leak can go down

### What the remaining leak is (`diag.py`)

A full simulation with `/analysis/exitInfo` records, for every particle that
enters the detector, where its track was born, with what energy, by which
process and in which volume. Optimised tip (e030), 1000 fresh decays, per
decay:

* **17 photons, prompt.** 93% arrive within 1 ns of the bunch crossing, so
  they are not late neutron-capture gammas. 12 are born in the
  **downstream** tip at z = 5–50 cm, mostly 0.5–5 cm under its outer surface,
  by bremsstrahlung and annihilation in showers. Lines that get past the
  upstream nozzle strike the downstream funnel at 20–50 cm, where the 10°
  cone leaves only 3–9 cm of tungsten, and ~1 MeV photons need about 1 cm per
  factor of 3.
* **8.8 neutrons, slow** (median 60–70 ns after the crossing; about 1 per
  decay is within 1 ns), from neutron-inelastic reactions in the tungsten.
  They leave through the tip cones (6) and the back sections (2.8).

### Mass (`mass.py`)

98% of the tungsten is in the layered section beyond 1 m, and there the
outer cone (17.6 cm at 1 m to 55 cm at 5.95 m) is far inside the 10°
acceptance, which would allow about 1 m of radius at 5.95 m. Its size is a
shielding choice. With the optimised tip, the same liner thickness and 4 cm
of cladding under a smaller outer radius at 5.95 m, on fresh decays with
the full simulation, relative to k4geo:

| back radius at 5.95 m | W per nozzle | all particles | photons | neutrons | energy |
|---|---|---|---|---|---|
| 55 cm (k4geo) | 28.5 t | 0.59 ± 0.03 | 0.55 ± 0.04 | 0.73 ± 0.05 | 0.79 ± 0.05 |
| 45 cm | 19.7 t | 0.67 ± 0.04 | 0.58 ± 0.04 | 0.91 ± 0.10 | 1.11 ± 0.11 |
| 35 cm | 12.8 t | 0.70 ± 0.04 | 0.64 ± 0.04 | 0.88 ± 0.06 | 1.17 ± 0.09 |
| 25 cm | 7.8 t | 0.87 ± 0.05 | 0.81 ± 0.05 | 1.04 ± 0.08 | 1.66 ± 0.12 |

* The outer tungsten is not free: slimming raises the leak. All of the extra
  leak leaves the **upstream** back section, near its far end (where the
  final-focus flux enters) and just behind the tip; the downstream back
  section's leak does not change.
* The 35 cm back section is a good trade: **12.8 t instead of 28.5 t of
  tungsten per nozzle (−55%)**, and still 30% fewer particles into the
  detector than k4geo. The leaked energy is then 17% above k4geo's, mostly as
  neutrons and photons out of the upstream back section.
* Even at 7.8 t (−73%) the optimised tip sends fewer particles into the
  detector than the full k4geo nozzle, but the leaked energy is ×1.7.

### What the tracker and the ECAL see (`occupancy.py`)

Counting every particle that crosses into the detector region over-weights
what the detector never sees. `occupancy.py` scores each leaked particle by
its chance to make a hit, using the MAIA_v0 envelopes in k4geo:

* **prompt only**: arrival within ±1 ns of the bunch crossing, after
  removing the time of flight from the IP. Slow neutrons (median 60–70 ns
  late) and capture gammas (µs) drop out;
* **tracker** (r 30–1500 mm, |z| ≤ 2306 mm), hits per silicon layer:
  - a charged particle counts if its **helix in the 5 T field can reach
    r = 30 mm**. A 2 MeV electron curls at 1.3 mm, so most of what leaves
    through the beam pipe at r = 24 mm spirals along it and never reaches the
    first vertex layer (k4geo: 1.17 prompt charged per decay leave there,
    0.46 could reach it);
  - a photon counts its **probability to interact in 300 µm of silicon**, and
    only if it **can free charge above threshold**: photoabsorption below
    60 keV, else the Compton edge, must exceed a 15 keV deposit (~4000
    electron-hole pairs). Lower-energy photons make no hit and do not count;
* **ECAL** (barrel and endcaps): prompt photons above 0.5 MeV whose straight
  path reaches it, counted and summed in energy.

Thresholds and window are parameters at the top of `occupancy.py`. Per
decay, k4geo gives **0.63 tracker hits per layer** (0.51 from charged
particles, 0.12 from photons) and **22.5 photons (44 MeV) into the ECAL**.
On fresh decays, full simulation, relative to k4geo:

| design | tracker hits | ECAL photons | ECAL energy | prompt particles | all particles | W per nozzle |
|---|---|---|---|---|---|---|
| k4geo | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 | 1.00 | 28.5 t |
| e030 (10 deg) | 0.49 ± 0.04 | 0.49 ± 0.04 | 0.46 ± 0.04 | 0.50 | 0.59 | 28.5 t |
| robust optimum | 0.76 ± 0.06 | 0.59 ± 0.06 | 0.58 ± 0.06 | 0.62 | 0.69 | 28.5 t |
| e030, back 45 cm | 0.49 ± 0.04 | 0.50 ± 0.04 | 0.48 ± 0.04 | 0.52 | 0.67 | 19.7 t |
| e030, back 35 cm | 0.52 ± 0.04 | 0.51 ± 0.04 | 0.49 ± 0.04 | 0.53 | 0.70 | 12.8 t |
| e030, back 25 cm | 0.52 ± 0.04 | 0.50 ± 0.04 | 0.48 ± 0.04 | 0.52 | 0.87 | 7.8 t |
| e030, 12.5 deg | 0.34 ± 0.03 | 0.29 ± 0.02 | 0.28 ± 0.02 | 0.32 | 0.41 | 31.8 t |
| e030, 15 deg | 0.21 ± 0.02 | 0.18 ± 0.02 | 0.16 ± 0.02 | 0.20 | 0.26 | 35.6 t |

* **The back sections beyond 1 m put nothing into the tracker or the
  ECAL**, in every design. So the slimmer back costs no occupancy: **with the
  optimised tip, a 25 cm back (7.8 t of tungsten per nozzle, −73%) gives the
  same tracker and ECAL occupancy (0.52, 0.50) as the full 28.5 t nozzle.**
  What slimming does raise is the slow-neutron and energy leak into the
  HCAL and muon endcaps and the forward region ("all particles" 0.59 → 0.87).
  Check that against their radiation budget before choosing the radius.
* With the optimised tip at 10°, what is left comes from the **downstream
  tip cone**: 9.6 of the 11 ECAL photons per decay, and about half the
  tracker term (the rest leaves through the beam pipe at the IP).
* The wider cone works on exactly that: at 15°, tracker 0.21 and ECAL 0.18.

### Standard figures for every design (`standard_figs.py`)

Every design simulated in full is shown with two standard figures:

* **The energy spectrum of what emerges**: kinetic energy of the photons,
  neutrons and e± entering the detector region, per decay, the designs
  overlaid (`figures/<set>_spectrum_{photon,neutron,electron}.pdf`). The
  tracker (15 keV in silicon) and ECAL (0.5 MeV) thresholds are marked.
* **Where the energy is deposited**: energy density per decay on an r-z
  mesh (5 mm × 2 cm, r < 60 cm, |z| < 6.2 m; the Geant4 scoring mesh from
  `geant4.edep_mesh`), with the nozzle outline on it, over the full length
  and for |z| < 2.5 m (`figures/<set>_edep_<design>_{full,tip}.pdf`), and the
  ratio to k4geo (`figures/<set>_edep_ratio_<design>.pdf`). The mesh total
  equals the per-event deposit sum, so nothing deposits outside it.

The maps need runs made since the mesh was added (the HP check and the
final validation). The spectra exist for every run. On the fresh decays
(`figures/fresh_spectrum_*.pdf`):

* **Photons:** the optimised tip removes them across 0.3–10 MeV, the band
  that the ECAL threshold keeps. The 15° cone removes four times more there.
  The 25 cm back adds photons at 1–100 MeV, from the upstream back section,
  but they leave far from the tracker and the ECAL acceptance (see the
  occupancy table).
* **Neutrons:** they peak at 0.1–1 MeV (evaporation), with a second bump at
  30–300 MeV. Slimming the back raises both; the wider cone lowers both.

### How far can the shape take it? (`bounds.py`)

To bound what *any* tip shape could do, the staged simulation was re-run
with the tips as perfect absorbers: a track touching tip tungsten is stopped
and not counted. What remains is the leak of the back sections and of what
reaches the detector without touching a tip.

| optimised bore, staged, all 3493 events | all particles | photons | neutrons | energy |
|---|---|---|---|---|
| tungsten alloy, 18 g/cm³ (as validated) | 0.617 ± 0.033 | 0.580 ± 0.037 | 0.721 ± 0.040 | 0.799 ± 0.039 |
| pure tungsten, 19.3 g/cm³ | 0.567 ± 0.030 | 0.512 ± 0.032 | 0.717 ± 0.038 | 0.753 ± 0.031 |
| depleted uranium, 19.05 g/cm³ | 0.700 ± 0.050 | 0.437 ± 0.028 | 1.457 ± 0.143 | 0.854 ± 0.061 |
| perfectly absorbing tip (floor) | 0.100 ± 0.006 | 0.055 ± 0.005 | 0.236 ± 0.014 | 0.320 ± 0.021 |
| perfectly absorbing k4geo tip (floor) | 0.093 ± 0.007 | 0.050 ± 0.005 | 0.223 ± 0.019 | 0.320 ± 0.021 |

* **The floor at the 10° acceptance is 0.10 of k4geo's particles.** The
  optimised tip is at 0.60, so no tip shape can gain more than ~6× from
  here, and a real tungsten tip will stay well above a perfect absorber.
  **Another order of magnitude below the current optimum (≈ 0.06 of k4geo)
  is below that floor:** it cannot come from reshaping the tip at this
  acceptance. It needs the back sections, the acceptance, or measures
  outside the nozzle as well.
* **Denser material helps a little.** Pure tungsten (19.3 g/cm³) instead of
  the 18 g/cm³ alloy: −8% particles, −12% photons. Depleted uranium cuts
  photons by 25% but doubles the neutrons.
* **The cone angle is the big lever.** The optimised bore inside a wider
  outer cone (full simulation, fresh decays, relative to k4geo):

  | outer cone | hidden polar angle | all particles | photons | neutrons | energy |
  |---|---|---|---|---|---|
  | 10° | 10.0° | 0.59 ± 0.03 | 0.55 ± 0.04 | 0.73 ± 0.05 | 0.79 ± 0.05 |
  | 12.5° | 12.3° | 0.41 ± 0.03 | 0.35 ± 0.02 | 0.58 ± 0.07 | 0.62 ± 0.07 |
  | 15° | 14.7° | 0.26 ± 0.01 | 0.22 ± 0.02 | 0.35 ± 0.03 | 0.40 ± 0.02 |

  Each 2.5° cuts the leak by about a third: the extra tungsten sits exactly
  where the diagnostics put the photons' birthplaces, between the downstream
  funnel and the detector. On this trend, another factor of 10 below the
  optimised 10° nozzle would need a cone of roughly 20–23°. That gives up the
  forward region down to |η| ≈ 1.6, an acceptance decision rather than a
  shielding one.

### Round 2, and a constraint it missed (`round2.py`)

Round 2 frees the bore out to 2 m and minimises tracker + ECAL occupancy.
**Its first 28 evaluations enforced a flat 3 mm minimum bore instead of the
5σ beam envelope, which k4geo's own bore follows beyond 1 m** (4.5 mm at
1.5 m, 6.0 mm at 2 m). 15 of the 28 shapes cut into the beam, among them every
one that beat e030. Two were validated on fresh decays before this was found:

| shape | bore at 2 m | tracker | ECAL | usable? |
|---|---|---|---|---|
| e030 (round 1) | 6.0 mm (5.0σ) | 0.48 ± 0.04 | 0.51 ± 0.04 | yes |
| r016 | 3.7 mm (3.1σ) | 0.23 ± 0.04 | 0.37 ± 0.07 | **no** |
| r019 | 3.0 mm (2.5σ) | 0.43 ± 0.09 | 0.13 ± 0.03 | **no** |

For a round Gaussian beam 0.8% and 4% of the muons lie outside those radii,
and the simulation does not include that loss. **e030 remains the best usable
shape.** What the two do show is that a tighter bore at 1-2 m is worth a
factor of 2-4, so a smaller beam envelope there (optics, or a lower n-sigma
requirement) would pay directly. The bore is now held outside the stay-clear;
the search continues from the same surrogate, which keeps all 28 as training
data.

### Reaching further forward (`eta_scan.py`)

A nozzle hides |η| > 2.44 today. A narrower cone gives that acceptance back
and costs occupancy. The scan puts e030's bore in projective cones:

| cone | hidden angle | sees to η | tungsten per nozzle |
|---|---|---|---|
| k4geo | 9.97° | 2.44 | 28.5 t |
| 8.5° | 8.50° | 2.6 | 26.7 t |
| 7.0° | 6.96° | 2.8 | 24.9 t |
| 5.7° | 5.70° | 3.0 | 23.6 t |

MAIA's ECAL endcap starts at η = 2.70, so beyond that the detector has to grow
as well. Occupancies: `results/eta_scan.json` (runs queued).

The muon tagger in the hollow core covers a separate range. Straight lines
from the IP cross at least 3 of its 5 planes for η = 3.34-4.75 with the 5 cm
wall around the bore, to 5.15 with 3 cm and 5.44 with 2 cm. That leaves a gap
at η = 2.44-3.34 which a narrower cone would shrink from one side and planes
starting closer to the IP from the other.

### What this means for the nozzle

1. **Reshape the tip; keep everything behind 1 m.** Recommended: **e030**
   (`results/nozzle_bo_best_e030.gdml`, blue in `figures/bo_profile.pdf`).
   The tip starts at 11.5 cm; the bore is 19.6 mm at the mouth, 14.2 mm at
   15 cm, 8.1 mm at 30 cm, a **5.6 mm throat at 50 cm**, then a **14–15 mm
   pocket** at 75–100 cm, closed by the k4geo 3 mm waist at 1 m. On fresh
   decays: photons 0.55 ± 0.04, neutrons 0.73 ± 0.05,
   energy 0.79 ± 0.05. It differs from k4geo only at |z| < 1 m: same
   outer cone and acceptance, same layered W/BCH2/W section, same waist.
   The robust optimum (`results/nozzle_bo_robust.gdml`) is a 5 mm straight
   pipe behind a 4.7 mm throat at 30 cm: a smaller but still large gain.
2. **Respect the throat cliff.** A throat below about 4 mm at 30 cm puts the
   hard core onto the tip. Design with at least 1 mm of margin, and re-check
   it against the real final-focus optics: the core's size is set by the
   lattice, and this source is a model.
3. **Keep the BCH2 liner and the tungsten core** (no liner: neutrons ×1.9;
   liner grown inward: energy ×1.2).
4. **The outer cone angle remains the acceptance trade-off**: 8° → 10° → 12°
   gives photons 1.33 → 1 → 0.80 and neutrons 1.17 → 1 → 0.66.

### Caveats

* **The final focus is a model.** It is a matched triplet with the published
  L*, β*, ε_N and field limit, but not the IMCC lattice. There are no fringe
  fields, no dipole correctors, and no magnet material beyond a 10 cm tungsten
  liner. Decays upstream of 40 m are not included. The source's photon count
  and energy scale with the real gradients, so absolute numbers carry that
  uncertainty. The *ranking* depends on the geometry of the flux (a hard core
  through the waist and a soft spray), which is generic.
* **No detector solenoid** in the nozzle and detector region. Charged
  leakage is counted at the nozzle surface, before the 5 T field would curl
  it.
* **FTFP_BERT without high-precision neutron data.** The liner's boron
  capture of thermal neutrons is modelled only approximately, so the liner
  results deserve a cross-check with `_HP` physics. Neutrons are counted at
  the nozzle surface, not as 1 MeV-equivalent fluence.
* **One beam simulated.** The μ⁺ beam mirrors it. Both nozzles are in the
  geometry, so the "downstream" leak of one beam is the "upstream" leak of
  the other.
* **Staging.** Particles that would cross the |z| = 1 m cut more than once
  are approximated: they are absorbed in stage A and re-launched in stage B.
  Checked against full simulation for three shapes (above), and the optimum
  itself is validated unstaged.
* **The optimisation's loss is particle counts.** Energy is not in it and is
  checked separately. A different detector priority (e.g. neutron fluence
  for the inner tracker) is a change of weights: `bo.py --w-neutron 2`.
* **The optimum is optimal for this source.** The throat position and radius
  respond to the hard core that passes the opposite waist, and that core is
  set by the lattice. Re-run the search with the real final-focus optics
  before building.
* **Statistics.** 2–3% of decays make half the leak. Effects of 10–15% in
  energy or neutrons need several thousand events per variant and several
  seeds to resolve.

### Reproduce

```bash
docker build -f studies/maia_nozzle/overlay.Dockerfile -t gdmltp-nozzle .
cd studies/maia_nozzle
python3 nozzle.py                                    # asserts the k4geo reference
python3 ff_source.py --ff-decays 3000 -o work/source # stage 1, ~25 min on 4 cores
python3 optimize.py run --stage scan   --events 1200 # ~15 min per variant
python3 optimize.py run --stage round2 --events 1200 # ... round3, round4, round5
python3 optimize.py run --stage final  --events 0 --first 1200
python3 optimize.py table --stage all --events 1200
python3 probe.py                                     # the IP-plane flux
python3 plots.py --tag n1200 --stage all --out figures
# the smooth optimisation
python3 staged.py stageA                             # once, ~35 min
python3 staged.py check                              # staged vs full
python3 bo.py run --budget 44                        # ~15 min per batch of 4
python3 bo.py report && python3 bo_plots.py
python3 validate_bo.py source && python3 validate_bo.py run && python3 validate_bo.py table
```


## How it works

Two GDMLTP stages, so that every nozzle variant is tested against the
**same** incoming particles:

```
 stage 1 (once)                                   stage 2 (per variant)
 mu- decays, s = 6-40 m  ─►  final-focus triplet  ─►  source.hepmc  ─►  nozzle variant ─► leak.hepmc
 (Michel e-, Twiss beam)     quad fields + SynRad     at z = -6 m       + Detector         tracks entering
 mu- decays, s = 0.06-6 m  ──────────────────────────►  (appended)       envelope          the detector
```

| file | what it does |
|---|---|
| `nozzle.py` | rebuilds the nozzle from the k4geo XML (constants evaluated; `Nozzle()` reproduces the k4geo z-planes, asserted by `check_reference()`), parametrises it, writes GDML with a `Detector` scoring envelope and the 2.3–2.4 cm Be beam pipe |
| `ff_optics.py` | a matched final-focus triplet and the decay electrons it produces |
| `ff_source.py` | stage 1: Geant4 transport through the triplet → `source.hepmc` |
| `evaluate.py` | stage 2: one variant against the source, scoring and paired statistics |
| `optimize.py` | the variant sets, the runs, the tables |
| `plots.py` | the figures (one panel per PDF) |
| `shape.py`, `staged.py` | the continuous tip space; staged (two-step) evaluation of a tip |
| `bo.py`, `bo_plots.py` | Bayesian optimisation over the tip space, its surrogate and figures |
| `validate_bo.py` | full-simulation check of the optimum on independent decays |
| `geometry_figs.py` | drawings of the nozzle: full longitudinal section, the first metre of k4geo and the optimised tip, and transverse cross-sections (figures `geom_*`, `xsec_*`) |
| `probe.py` | diagnostic: the flux crossing the IP plane (a recording, non-stopping disk at z = 0) |
| `overlay.Dockerfile` | rebuilds this checkout's g4sim on the published image |
| `results/` | the scan and held-out tables (JSON), the source bookkeeping, and GDML for k4geo, the recommended tip-at-10 cm nozzle and the rejected candidate |
| `figures/` | the PDFs referenced below |

All Geant4 runs go through `gdmltp run --config <yaml>`; every generated
config, macro and GDML is kept in the run directories.

### The source: decay electrons through the final focus

There is no public field map for the 10 TeV final focus, so the source is a
model built on the published baseline (IMCC, [arXiv:2504.21417](https://arxiv.org/pdf/2504.21417)):
L* = 6 m, β* = 1.5 mm, ε_N = 25 µm, a quadrupole triplet with no dipole
component and at most 20 T at the coil aperture.

* **Optics.** `ff_optics.py` solves the triplet (Q1 = Q3 = 9 m, Q2 = 14 m,
  1 m gaps) so that β* = 1.5 mm, α* = 0 at the IP maps to a parallel beam
  (α_x = α_y = 0) at the far end. Result: Q1/Q3 at +115.8 T/m, Q2 at
  −138.1 T/m. Apertures are sized to 5 σ_max + 1 cm, i.e. 6.2, 10.5 and
  15.1 cm, with pole-tip fields of 7.2, 14.5 and 17.5 T. The triplet ends 40 m
  from the IP.
* **Decays.** Uniform in path length: γcτ = 31 168 km, so the decay rate is
  flat over the 40 m. That is 5.8 × 10⁴ decays per metre per bunch of
  1.8 × 10¹², or 2.3 × 10⁶ per bunch crossing per beam over s = 0.06–40 m.
  The muon at the decay point is drawn from the local Twiss ellipse. Its
  electron comes from an exact unpolarised Michel decay, x²(3 − 2x) in the
  rest frame, boosted to the lab, so energy and angle are correlated.
* **Transport.** Electrons from the triplet region (s = 6–40 m) are tracked
  by g4sim through `G4QuadrupoleMagField` volumes (`/detector/volumeField`)
  with `G4SynchrotronRadiation` on (`/physics_lists/em/SyncRadiation`). Each
  aperture is lined with 10 cm of the nozzle's tungsten alloy. Everything
  reaching the plane z = −6 m inside r = 60 cm is recorded there and stopped
  (`exit_enter` + `exit_kill` on an `Interface` slab). Electrons from decays
  inside the nozzle bore (s = 0.06–6 m) see no field and are written directly
  at their decay point.

### Scoring: what the nozzle radiates into the detector

The `Detector` volume is the vacuum envelope around everything that is not
nozzle or beam pipe: r < 6.4 m, |z| < 5.95 m. Its inner surface follows the
nozzle's outer cone, and near the IP the beam pipe's outer radius. Every
track **entering** it is written to `leak.hepmc` and stopped
(`/analysis/exitEnter`, `/analysis/exitKill`), so each particle the nozzle
radiates is counted once, with its energy, species and the point where it
crossed. Neutrinos are dropped. `totalEdep` gives the energy the nozzles
stopped.

Both nozzles are in the geometry. Only the μ⁻ beam is simulated; the μ⁺
beam is its mirror image, so the per-bunch-crossing totals are twice the
numbers quoted here.

### Statistics

Leakage is dominated by rare events. Of the 1200 scan events, about 530 put
anything into the detector, and **20–40 of them (2–3%) carry half the leaked
energy and half the photons**. Three things keep the comparison honest:

* **Common random numbers.** Every variant replays the same events (a fixed
  shuffle of `source.hepmc`). Differences are quoted as paired ratios
  Σ variant / Σ k4geo over the same events, with bootstrap errors that
  resample events. The spread from *where* each TeV electron lands cancels
  in the ratio.
* **A seed control.** k4geo was run twice on the same 1200 events with
  different Geant4 seeds. The two runs differ by **20% in leaked energy and
  17% in neutrons, but only 5% in photons**. That is about twice what the
  event bootstrap claims for energy and neutrons, because a TeV shower's
  leakage is itself heavy-tailed. The reference is therefore the per-event
  average of both k4geo seeds, and the figures shade this seed-to-seed band.
  At 1200 events the scan resolves photon changes of about 10% and up, and
  energy or neutron changes of about 30% and up.
* **Held-out confirmation.** The candidate chosen from the scan is re-run
  against k4geo on the 2293 source events the scan never saw, with two seeds
  per geometry. That avoids a winner's-curse bias from picking the best of
  ~20 noisy variants.

Throughput: ~0.8 s per decay on 4 cores. Geant4 FTFP_BERT, default
0.7 mm production cut, the per-step and per-track ntuple records off
(`/analysis/recordSteps false`; a 1 TeV shower in the alloy is ~3 × 10⁶
steps).
