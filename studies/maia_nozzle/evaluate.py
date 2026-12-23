"""Stage 2: replay the common source through one nozzle variant and score what
it radiates into the detector.

Every variant sees the SAME source events (the stage-1 `source.hepmc`, split
into chunks once), so variant-to-variant differences are paired, event by
event: the large event-to-event spread of where a TeV electron lands cancels
in a comparison.

Scoring (g4sim, per event): every track ENTERING the `Detector` envelope (all
space outside the nozzles and the Be pipe, r < 6.4 m, |z| < 5.95 m) is written
to `leak.hepmc` and stopped there, so each particle is counted once, at the
nozzle surface it came out of. `totalEdep` is the energy the nozzles (and the
1 mm Be pipe) absorbed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hepmc_io import read_events, write_events  # noqa: E402
import nozzle as nzm  # noqa: E402

NEUTRINOS = {12, 14, 16}
# species classes for the leak record
CLASSES = {"gamma": (22,), "neutron": (2112,), "e": (11,), "mu": (13,)}
M_BY_PDG = {}


def split_source(source, n_chunks, out_dir, n_events=None, shuffle_seed=11, first=0):
    """Shuffle source.hepmc (fixed seed: the same order for every variant),
    keep the first n_events, and split into n_chunks files.

    Returns (chunks [(path, first_index, n)], kinetic energy in per event,
    origin per event: 1 = triplet decay, 0 = decay inside the nozzle bore)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = list(read_events(source))
    order = np.random.default_rng(shuffle_seed).permutation(len(events))
    events = [events[i] for i in order]
    events = events[first:]
    if n_events:
        events = events[:n_events]
    idx = np.array_split(np.arange(len(events)), n_chunks)
    chunks = []
    for k, ii in enumerate(idx):
        if len(ii) == 0:
            continue
        p = out_dir / f"chunk{k}.hepmc"
        if not p.exists():
            write_events(p, [events[i] for i in ii])
        chunks.append((p, int(ii[0]), len(ii)))
    origins = np.array([0 if ev["attrs"].get("origin") == "drift" else 1 for ev in events])
    e_in = np.array([sum(p["e"] - p["m"] for p in ev["particles"]) for ev in events])
    return chunks, e_in, origins


# r-z energy-deposition mesh scored in every full simulation (the nozzles
# end at |z| = 5.95 m and reach r = 55 cm): 5 mm in r, 2 cm in z
MESH = {"rmax_cm": 60.0, "halfz_cm": 620.0, "n_r": 120, "n_z": 620, "file": "edep_mesh.csv",
        "fluence": ["charged", "neutron"]}     # + fluence maps, /cm2 (fluence_<kind>.csv)


def read_mesh(path):
    """G4ScoringManager CSV dump of the cylinder mesh -> array [n_r, n_z] (MeV)."""
    cols = None
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "," in line:
                    cols = [c.strip().split()[0].split("(")[0] for c in line[1:].split(",")]
                continue
            if line.strip():
                rows.append([float(v) for v in line.split(",")])
    a = np.array(rows)
    names = [c.lower() for c in cols]
    ir, iz = a[:, names.index("ir")].astype(int), a[:, names.index("iz")].astype(int)
    val = a[:, names.index("total")]
    out = np.zeros((ir.max() + 1, iz.max() + 1))
    np.add.at(out, (ir, iz), val)
    return out


# muon pairs from photons (Bethe-Heitler) and from positron annihilation are
# off by default in the reference lists; a TeV shower in tungsten makes real
# ones, the background of a forward muon tagger. On in every full simulation
# since the tagger study (factors > 1 bias the rate; tagger.py reweights).
MUON_PHYSICS = ["/physics_lists/em/GammaToMuons true", "/physics_lists/em/PositronToMuons true"]


# MAIA's coil (k4geo MAIA_v0: 5 T, inner radius 1.5 m + 3 cm tank, 29.7 cm of
# coil, half length 2.307 m) as a finite solenoid without iron: 3.9 T on axis at
# z = 1.7 m, 0.4 T at 5.3 m. Runs before December 22 2026 had no field here.
SOLENOID = {"tesla": 5.0, "radius_m": 1.678, "half_length_m": 2.307}


def stage2_config(gdml_name, chunk_name, n, seed, cuts=None, info=False, physics_list=None,
                  mesh=True, extra=None):
    g4 = {
        "hepmc_input": chunk_name,
        "record_steps": False,
        "record_tracks": False,
        "exit_hepmc": "leak.hepmc",
        "exit_volume": "Detector",
        "exit_enter": True,
        "exit_kill": True,
    }
    if cuts:
        g4["cuts"] = cuts
    if info:
        g4["exit_info"] = "leak_info.csv"
    if physics_list:
        g4["physics_list"] = physics_list
    if mesh:
        g4["edep_mesh"] = dict(MESH)
    g4["pre_init"] = list(MUON_PHYSICS)
    g4["solenoid"] = dict(SOLENOID)
    g4.update(extra or {})
    return {"generator": "geant4", "geometry": {"gdml": gdml_name},
            "beam": {"particle": "e-", "energy": "1 GeV"},
            "run": {"events": int(n), "output": "output.root", "seed": int(seed)},
            "geant4": g4}


def _run(cfg_path, outdir, log):
    from staged import finished
    if finished(cfg_path.parent, cfg_path.name):
        return
    env = dict(os.environ)
    env.setdefault("GDMLTP_IMAGE_GEANT4", "gdmltp-nozzle")
    with open(log, "w") as f:
        r = subprocess.run(["gdmltp", "run", "--config", cfg_path.name, "-o", str(outdir)],
                           stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cfg_path.parent)
    if r.returncode != 0:
        raise RuntimeError(f"gdmltp run failed: {cfg_path} (log {log})")
    finished(cfg_path.parent, cfg_path.name, mark=True)


def _edep(run_dir):
    import uproot
    for name in ("output.root", "output_0.root"):
        p = Path(run_dir) / name
        if p.exists():
            with uproot.open(p) as f:
                return f["tree"]["totalEdep"].array(library="np")
    raise FileNotFoundError(f"no output.root in {run_dir}")


# The scoring mesh is a parallel world navigated at every step: it makes a
# run ~10x slower whatever its binning (24 events of k4geo: 114 s without,
# 1160 s with 120x620 bins, 567 s even with 24x62).  So the occupancy run
# goes without it, and the maps come from a second run with the mesh on the
# first N_MESH events (spread over the chunks, the same events for every
# design), scaled by n_events / N_MESH so they stay sums over the whole run.
N_MESH = 160


def _mesh_pass(tasks, chunks, gdml_name, seed, cuts, physics_list, extra, jobs, n_mesh):
    per = max(1, n_mesh // len(tasks))
    mtasks = []
    for k, (d, first, n) in enumerate(tasks):
        m = min(per, n)
        md = d / "mesh"
        md.mkdir(exist_ok=True)
        src = chunks[k][0]
        evs = []
        for e in read_events(src):
            evs.append(e)
            if len(evs) >= m:
                break
        write_events(md / "mesh_chunk.hepmc", evs)
        (md / gdml_name).write_bytes((d / gdml_name).read_bytes())
        cfg = stage2_config(gdml_name, "mesh_chunk.hepmc", m, seed + 1000 + k, cuts, False,
                            physics_list, True, extra)
        (md / "stage2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        mtasks.append((md, m))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda t: _run(t[0] / "stage2.yaml", t[0] / "run", t[0] / "run.log"), mtasks))
    return [(md / "run", m) for md, m in mtasks]


def evaluate(nz: nzm.Nozzle, chunks, workdir, seed=7, jobs=4, cuts=None, keep=False, info=False,
             physics_list=None, mesh=True, extra=None, n_mesh=N_MESH):
    """Run the variant on every chunk; return the per-event / per-crossing
    record (dict of numpy arrays) and save it as workdir/result.npz.
    With mesh, the r-z maps come from a separate pass on n_mesh events
    (n_mesh=None: score the mesh in the main run itself)."""
    workdir = Path(workdir).resolve()   # gdmltp runs in the chunk dir
    workdir.mkdir(parents=True, exist_ok=True)
    res_path = workdir / "result.npz"
    if res_path.exists():
        return dict(np.load(res_path, allow_pickle=True))
    gdml_name = "nozzle.gdml"
    tasks = []
    for k, (chunk, first, n) in enumerate(chunks):
        d = workdir / f"c{k}"
        d.mkdir(exist_ok=True)
        if hasattr(nz, "write"):
            nz.write(d / gdml_name)          # e.g. shape.TipNozzle
        else:
            nzm.write(nz, d / gdml_name)
        link = d / chunk.name
        if not link.exists():
            os.link(chunk, link) if chunk.stat().st_dev == d.stat().st_dev else \
                link.write_bytes(chunk.read_bytes())
        cfg = stage2_config(gdml_name, chunk.name, n, seed + k, cuts, info, physics_list,
                            mesh and n_mesh is None, extra)
        (d / "stage2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        tasks.append((d, first, n))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda t: _run(t[0] / "stage2.yaml", t[0] / "run", t[0] / "run.log"), tasks))

    n_tot = sum(n for _, _, n in tasks)
    edep = np.zeros(n_tot)
    rz = None
    flu = {}
    if mesh and n_mesh is not None:
        mruns = _mesh_pass(tasks, chunks, gdml_name, seed, cuts, physics_list, extra, jobs, n_mesh)
        n_scored = sum(m for _, m in mruns)
    else:
        mruns = [(d / "run", n) for d, _, n in tasks]
        n_scored = n_tot
    for rd, _ in mruns:
        m = rd / MESH["file"]
        if m.exists():
            rz = read_mesh(m) if rz is None else rz + read_mesh(m)
        for kind in MESH["fluence"]:
            f = rd / f"fluence_{kind}.csv"
            if f.exists():
                flu[kind] = read_mesh(f) + flu.get(kind, 0.0)
        if not keep and mesh and n_mesh is not None:   # the main runs' files are read below
            for f in rd.glob("*.root"):
                f.unlink()
    scale = n_tot / n_scored        # mesh sums stand for the whole run
    cx = {k: [] for k in ("event", "pdg", "ke", "x", "y", "z", "px", "py", "pz", "t")}
    for d, first, n in tasks:
        edep[first:first + n] = _edep(d / "run")
        for i, ev in enumerate(read_events(d / "run" / "leak.hepmc")):
            for p in ev["particles"]:
                if abs(p["pdg"]) in NEUTRINOS:
                    continue
                cx["event"].append(first + ev["number"])
                cx["pdg"].append(p["pdg"])
                cx["ke"].append(p["e"] - p["m"])
                cx["x"].append(p["x"]); cx["y"].append(p["y"]); cx["z"].append(p["z"])
                cx["px"].append(p["px"]); cx["py"].append(p["py"])
                cx["pz"].append(p["pz"]); cx["t"].append(p["t"])
        if not keep:
            for f in (d / "run").glob("*.root"):
                f.unlink()
    out = {f"cx_{k}": np.array(v) for k, v in cx.items()}
    out["edep"] = edep
    if rz is not None:       # deposited energy, MeV summed over all events
        out["edep_rz"] = rz * scale
        out["edep_rz_extent"] = np.array([MESH["rmax_cm"], MESH["halfz_cm"]])
        out["mesh_events"] = np.array(n_scored)
    for kind, a in flu.items():   # fluence [/cm2] summed over all events
        out[f"fluence_{kind}_rz"] = a * scale
    out["params"] = np.array(json.dumps(nz.to_dict()))
    np.savez_compressed(res_path, **out)
    return out


# ------------------------------------------------------------------- metrics
def per_event(res, n_events, ke_min=0.0):
    """Per-event leak sums: energy, and counts by species (ke > ke_min MeV)."""
    ev = res["cx_event"].astype(int)
    pdg = np.abs(res["cx_pdg"].astype(int))
    ke = res["cx_ke"]
    sel = ke > ke_min
    out = {"E": np.bincount(ev[sel], weights=ke[sel], minlength=n_events),
           "N": np.bincount(ev[sel], minlength=n_events).astype(float)}
    for name, codes in CLASSES.items():
        m = sel & np.isin(pdg, codes)
        out[f"N_{name}"] = np.bincount(ev[m], minlength=n_events).astype(float)
        out[f"E_{name}"] = np.bincount(ev[m], weights=ke[m], minlength=n_events)
    m = sel & ~np.isin(pdg, [22, 2112, 11, 13])
    out["N_other"] = np.bincount(ev[m], minlength=n_events).astype(float)
    out["edep"] = res["edep"]
    return out


def summary(res, n_events, n_decays, ke_min=0.0, n_boot=400, seed=1):
    """Means per DECAY (events with no particle reaching the nozzle count as
    zeros), with bootstrap standard errors."""
    runs = res if isinstance(res, (list, tuple)) else [res]
    pes = [per_event(r, n_events, ke_min) for r in runs]
    pe = {k: np.mean([p[k] for p in pes], axis=0) for k in pes[0]}
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n_events, size=(n_boot, n_events))
    out = {}
    for k, v in pe.items():
        out[k] = float(v.sum() / n_decays)
        out[k + "_err"] = float(v[boot].sum(axis=1).std() / n_decays)
    return out


def paired_ratio(res_a, res_b, n_events, key="E", ke_min=0.0, n_boot=400, seed=2):
    """sum(b)/sum(a) over the same events, with a paired bootstrap error.

    res_a / res_b may each be a LIST of runs of one geometry (different
    Geant4 seeds on the same events): their per-event values are averaged."""
    def pe(r):
        runs = r if isinstance(r, (list, tuple)) else [r]
        return np.mean([per_event(x, n_events, ke_min)[key] for x in runs], axis=0)
    a = pe(res_a)
    b = pe(res_b)
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n_events, size=(n_boot, n_events))
    r = b.sum() / a.sum()
    rb = b[boot].sum(axis=1) / np.maximum(a[boot].sum(axis=1), 1e-300)
    return float(r), float(rb.std())


REGIONS = (("beam pipe, |z| < 14 cm", 0.0, 140.0),
           ("tip cone, 14 cm-1 m", 140.0, 1000.0),
           ("cladding, |z| > 1 m", 1000.0, 1e9))


def regions(res, n_decays):
    """Leak per decay by where it enters the detector: upstream (z < 0) or
    downstream nozzle side x {beam pipe near the IP, tip cone, cladding}.
    Returns rows (side, region, MeV, photons, neutrons) per decay."""
    z = res["cx_z"]
    ke = res["cx_ke"]
    pdg = np.abs(res["cx_pdg"].astype(int))
    rows = []
    for side, s in (("upstream", z < 0), ("downstream", z > 0)):
        for name, lo, hi in REGIONS:
            m = s & (np.abs(z) >= lo) & (np.abs(z) < hi)
            rows.append((side, name, ke[m].sum() / n_decays,
                         ((pdg == 22) & m).sum() / n_decays,
                         ((pdg == 2112) & m).sum() / n_decays))
    return rows
