"""Stage 1: decay electrons of the incoming 5 TeV mu- beam, through the final
focus, into the nozzle region -> `source.hepmc`, the common input every
nozzle variant is then tested against.

    python3 studies/maia_nozzle/ff_source.py --ff-decays 4000 --jobs 4 -o work/source

Two populations, both uniform in decay length (one event = one muon decay):

  * FF decays, s = 6 m ... 40 m upstream of the IP, inside the triplet: the
    electron is tracked by Geant4 (GDMLTP, g4sim) through the quadrupole fields
    with synchrotron radiation ON, between tungsten aperture liners. Everything
    that reaches the plane z = -6 m (L*, 5 cm before the nozzle's end face)
    inside r = 60 cm is recorded there and stopped (exit_enter + exit_kill on the
    `Interface` slab): electrons, the synchrotron photon fan, and what leaks out
    of liner showers.
  * Drift decays, s = 6 cm ... 6 m (inside the nozzle bore): no field; the
    electron is written directly at its decay point.

Neutrinos are dropped (they never interact in the detector) and so are nuclear
fragments (g4sim's HepMC reader resolves elementary PDG codes only; they are
<1e-4 of the energy crossing the plane).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ff_optics as fo  # noqa: E402
from hepmc_io import read_events, write_events  # noqa: E402

LINER_T_CM = 10.0          # tungsten aperture liner thickness
INTERFACE_R_CM = 60.0
Z_INTERFACE_CM = -600.0
S_TIP_M = 0.06


def triplet():
    return fo.FinalFocus(l1=9.0, l2=14.0, l3=9.0, gap=1.0).solve()


def ff_gdml(ff) -> str:
    """Stage-1 geometry: the triplet's field apertures (vacuum, one LV per
    quad, for /detector/volumeField), tungsten liners around them and in the
    gaps, and the Interface slab at z = -600..-599 cm."""
    solids, vols, places = [], [], []
    segs = []
    for q in ff.quads:
        segs.append((q.name, q.s0, q.s1, q.aperture))
    # gaps take the smaller neighbouring aperture
    for a, b in zip(ff.quads, ff.quads[1:]):
        segs.append((f"Gap{a.name}{b.name}", a.s1, b.s0, min(a.aperture, b.aperture)))
    for name, s0, s1, ap in segs:
        ap_cm = 100 * ap
        hz = 50.0 * (s1 - s0)                     # cm half length
        zc = -50.0 * (s0 + s1) * 1.0              # cm centre (z = -s)
        solids.append(f'    <tube name="{name}_s" rmin="0" rmax="{ap_cm:.4f}" z="{2*hz:.4f}" '
                      f'deltaphi="360" aunit="deg" lunit="cm"/>')
        solids.append(f'    <tube name="{name}Liner_s" rmin="{ap_cm:.4f}" rmax="{ap_cm + LINER_T_CM:.4f}" '
                      f'z="{2*hz:.4f}" deltaphi="360" aunit="deg" lunit="cm"/>')
        vols.append(f'    <volume name="{name}"><materialref ref="Vacuum"/><solidref ref="{name}_s"/></volume>')
        vols.append(f'    <volume name="{name}Liner"><materialref ref="Tungsten_Alloy"/>'
                    f'<solidref ref="{name}Liner_s"/></volume>')
        for v in (name, f"{name}Liner"):
            places.append(f'      <physvol name="{v}_pv"><volumeref ref="{v}"/>'
                          f'<position name="{v}_pos" unit="cm" x="0" y="0" z="{zc:.4f}"/></physvol>')
    solids.append(f'    <tube name="Interface_s" rmin="0" rmax="{INTERFACE_R_CM}" z="1.0" '
                  f'deltaphi="360" aunit="deg" lunit="cm"/>')
    vols.append('    <volume name="Interface"><materialref ref="Vacuum"/><solidref ref="Interface_s"/></volume>')
    places.append(f'      <physvol name="Interface_pv"><volumeref ref="Interface"/>'
                  f'<position name="Interface_pos" unit="cm" x="0" y="0" z="{Z_INTERFACE_CM + 0.5}"/></physvol>')
    half_z = 100 * ff.s_end + 200.0
    solids.append(f'    <box name="World_s" x="600" y="600" z="{2*half_z:.1f}" lunit="cm"/>')
    world = ('    <volume name="World"><materialref ref="Vacuum"/><solidref ref="World_s"/>\n'
             + "\n".join(places) + "\n    </volume>")
    from nozzle import MATERIALS
    return ("<?xml version=\"1.0\"?>\n<!-- Final-focus triplet model for the MAIA nozzle study "
            "(studies/maia_nozzle/ff_source.py).\n" + ff.summary() + " -->\n<gdml>\n" + MATERIALS
            + "  <solids>\n" + "\n".join(solids) + "\n  </solids>\n  <structure>\n"
            + "\n".join(vols) + "\n" + world + "\n  </structure>\n"
            "  <setup name=\"Default\" version=\"1.0\"><world ref=\"World\"/></setup>\n</gdml>\n")


def stage1_config(ff, gdml_name, primaries, n_events, seed):
    return {
        "generator": "geant4",
        "geometry": {"gdml": gdml_name},
        "beam": {"particle": "e-", "energy": "1 GeV"},   # unused: hepmc_input
        "run": {"events": int(n_events), "output": "output.root", "seed": int(seed)},
        "geant4": {
            "hepmc_input": primaries,
            "synchrotron": True,
            "volume_fields": [{"volume": q.name, "quad": round(float(q.gradient), 4)} for q in ff.quads],
            "record_steps": False,
            "record_tracks": False,
            "exit_hepmc": "interface.hepmc",
            "exit_volume": "Interface",
            "exit_enter": True,
            "exit_kill": True,
            "exit_min_ke": "100 keV",
        },
    }


def run_gdmltp(cfg_path, outdir, log):
    env = dict(os.environ)
    env.setdefault("GDMLTP_IMAGE_GEANT4", "gdmltp-nozzle")
    with open(log, "w") as f:
        r = subprocess.run(["gdmltp", "run", "--config", str(cfg_path), "-o", str(outdir)],
                           stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cfg_path.parent)
    if r.returncode != 0:
        raise RuntimeError(f"gdmltp run failed for {cfg_path}; see {log}")


def keep_particle(pdg):
    a = abs(pdg)
    return a not in (12, 14, 16) and a < 1000000000


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ff-decays", type=int, default=4000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("-o", "--out", default="work/source")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    ff = triplet()
    (out / "ff.gdml").write_text(ff_gdml(ff))

    s_ff = (fo.L_STAR, ff.s_end)
    s_dr = (S_TIP_M, fo.L_STAR)
    n_ff = a.ff_decays
    n_dr = int(round(n_ff * (s_dr[1] - s_dr[0]) / (s_ff[1] - s_ff[0])))

    # ---- stage 1: FF decays through the triplet, in parallel chunks
    chunks = np.array_split(np.arange(n_ff), a.jobs)
    ev_ff = fo.decay_electrons(ff, n_ff, *s_ff, rng)
    jobs = []
    for j, idx in enumerate(chunks):
        d = out / f"stage1_{j}"
        d.mkdir(exist_ok=True)
        sub = {k: v[idx] for k, v in ev_ff.items()}
        fo.write_hepmc(d / "primaries.hepmc", sub, first_event=int(idx[0]))
        (d / "ff.gdml").write_text((out / "ff.gdml").read_text())
        cfg = stage1_config(ff, "ff.gdml", "primaries.hepmc", len(idx), a.seed + 1000 + j)
        (d / "stage1.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        jobs.append(d)
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda d: run_gdmltp(d / "stage1.yaml", d / "run", d / "run.log"), jobs))

    # ---- merge: interface crossings (one event per FF decay that sent
    # anything through) + drift-region electrons
    events = []
    n_cross_dropped = 0
    e_dropped = 0.0
    for d in jobs:
        for ev in read_events(d / "run" / "interface.hepmc"):
            parts = [p for p in ev["particles"] if keep_particle(p["pdg"])]
            n_cross_dropped += len(ev["particles"]) - len(parts)
            e_dropped += sum(p["e"] for p in ev["particles"]
                             if not keep_particle(p["pdg"]) and abs(p["pdg"]) not in (12, 14, 16))
            if parts:
                events.append({"origin": "ff", "particles": parts})
    n_ff_events = len(events)
    ev_dr = fo.decay_electrons(ff, n_dr, *s_dr, rng)
    m_e = 0.51099895
    for i in range(n_dr):
        events.append({"origin": "drift", "particles": [{
            "pdg": 11, "px": 1e3 * ev_dr["px"][i], "py": 1e3 * ev_dr["py"][i],
            "pz": 1e3 * ev_dr["pz"][i], "e": 1e3 * ev_dr["E"][i], "m": m_e,
            "x": ev_dr["x"][i], "y": ev_dr["y"][i], "z": ev_dr["z"][i], "t": 0.0}]})
    write_events(out / "source.hepmc", events)

    # bookkeeping for normalisation
    e_in_ff = float(1e3 * ev_ff["E"].sum())
    e_cross = float(sum(p["e"] for ev in events[:n_ff_events] for p in ev["particles"]))
    pdg_counts = {}
    pdg_energy = {}
    for ev in events[:n_ff_events]:
        for p in ev["particles"]:
            k = str(p["pdg"])
            pdg_counts[k] = pdg_counts.get(k, 0) + 1
            pdg_energy[k] = pdg_energy.get(k, 0.0) + p["e"]
    meta = {
        "triplet": [{"name": q.name, "s0_m": q.s0, "s1_m": q.s1, "gradient_T_per_m": q.gradient,
                     "aperture_cm": 100 * q.aperture} for q in ff.quads],
        "s_ff_m": s_ff, "s_drift_m": s_dr,
        "n_decays_ff": n_ff, "n_decays_drift": n_dr, "n_decays": n_ff + n_dr,
        "n_events_ff_reaching_nozzle": n_ff_events,
        "n_events": len(events),
        "decays_per_bunch": fo.decays_per_bunch_per_m() * (s_ff[1] - s_dr[0]),
        "decays_per_bunch_per_m": fo.decays_per_bunch_per_m(),
        "E_electrons_ff_MeV": e_in_ff,
        "E_crossing_interface_MeV": e_cross,
        "E_drift_electrons_MeV": float(1e3 * ev_dr["E"].sum()),
        "crossings_by_pdg": pdg_counts, "crossing_energy_by_pdg_MeV": pdg_energy,
        "dropped_crossings": n_cross_dropped, "dropped_nonneutrino_energy_MeV": e_dropped,
        "seed": a.seed,
    }
    (out / "source.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
