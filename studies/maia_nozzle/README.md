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

<!-- RESULTS -->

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
| `overlay.Dockerfile` | rebuilds this checkout's g4sim on the published image |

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

Leakage is dominated by rare events. In the pilot, one decay out of 47
produced a third of all crossings, and in the scan the top five events carry
about 40% of the leak. Three things keep the comparison honest:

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
