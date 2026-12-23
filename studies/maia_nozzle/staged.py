"""Staged evaluation of tip shapes (see shape.py for the decomposition).

    python3 staged.py stageA                 # once: all source events, ~45 min
    python3 staged.py check                  # staged vs full simulation, k4geo & scan variants

`evaluate_tip(tip, ...)` runs stage B for one candidate and returns per-event
leak arrays that already include the fixed stage-A part, so the numbers are
directly comparable with evaluate.py's full simulations.
"""
from __future__ import annotations

import hashlib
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
import evaluate as ev  # noqa: E402
import shape  # noqa: E402
from hepmc_io import read_events, write_events  # noqa: E402

WORK = HERE / "work"
STAGEA = WORK / "stageA"
NEUTRINOS = {12, 14, 16}
NUDGE_MM = 1e-3     # start replayed particles 1 um inside the region they entered


EXTRA = {}          # more geant4 keys for every candidate's run (hotspots.py: physics list, lineage)


def finished(d, cfg, mark=False):
    """Has d been run to the end with this configuration and geometry?"""
    key = hashlib.sha256(b"".join(p.read_bytes() for p in [d / cfg, *sorted(d.glob("*.gdml"))])).hexdigest()
    m = d / "finished"
    if mark:
        m.write_text(key)
    return m.exists() and m.read_text() == key and (d / "run").exists()


def _gdmltp(cfg, d):
    d.mkdir(parents=True, exist_ok=True)
    (d / "cfg.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if finished(d, "cfg.yaml"):
        return
    env = dict(os.environ)
    env.setdefault("GDMLTP_IMAGE_GEANT4", "gdmltp-nozzle")
    with open(d / "run.log", "w") as f:
        r = subprocess.run(["gdmltp", "run", "--config", "cfg.yaml", "-o", "run"],
                           cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"gdmltp run failed in {d}")
    finished(d, "cfg.yaml", mark=True)


def _cfg(gdml, src, n, seed, exit_volume):
    g4 = {"hepmc_input": src, "record_steps": False, "record_tracks": False,
          "exit_hepmc": "out.hepmc", "exit_volume": exit_volume,
          "exit_enter": True, "exit_kill": True,
          "solenoid": dict(ev.SOLENOID)}      # rounds 1 and 2 ran without a field
    return {"generator": "geant4", "geometry": {"gdml": gdml},
            "beam": {"particle": "e-", "energy": "1 GeV"},
            "run": {"events": int(n), "output": "output.root", "seed": int(seed)},
            "geant4": g4}


# ------------------------------------------------------------------ stage A
def stage_a(jobs=4, seed=7):
    chunks, e_in, origin = ev.split_source(WORK / "source" / "source.hepmc", jobs,
                                           WORK / "chunks_all", None)
    gd = shape.gdml(None)
    tasks = []
    for k, (chunk, first, n) in enumerate(chunks):
        d = STAGEA / f"c{k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stageA.gdml").write_text(gd)
        if not (d / chunk.name).exists():
            os.link(chunk, d / chunk.name)
        (d / "first").write_text(str(first))
        tasks.append((d, _cfg("stageA.gdml", chunk.name, n, seed + k, ["TipZone", "Detector"])))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda t: _gdmltp(t[1], t[0]), tasks))
    collect_stage_a()


def collect_stage_a():
    """stageA/tipzone.hepmc: per source event that sent anything into the
    tip zone, the particles to replay (nudged inward); stageA/fixed.npz: the
    stage-A detector crossings (the fixed part of every candidate's leak) and
    the event map."""
    tip_events, index = [], []
    cx = {k: [] for k in ("event", "pdg", "ke", "x", "y", "z", "px", "py", "pz", "t")}
    edep = []
    n_total = 0
    for d in sorted(STAGEA.glob("c*")):
        first = int((d / "first").read_text())
        edep.append(ev._edep(d / "run"))
        for e in read_events(d / "run" / "out.hepmc", statuses=None):
            i = first + e["number"]
            n_total = max(n_total, i + 1)
            replay = []
            for p in e["particles"]:
                if abs(p["pdg"]) in NEUTRINOS:
                    continue
                if p["status"] == 1:
                    pm = np.sqrt(p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2) or 1.0
                    q = dict(p)
                    for c, pc in (("x", "px"), ("y", "py"), ("z", "pz")):
                        q[c] = p[c] + NUDGE_MM * p[pc] / pm
                    replay.append(q)
                else:
                    cx["event"].append(i); cx["pdg"].append(p["pdg"])
                    cx["ke"].append(p["e"] - p["m"])
                    for c in ("x", "y", "z", "px", "py", "pz", "t"):
                        cx[c].append(p[c])
            if replay:
                tip_events.append({"particles": replay})
                index.append(i)
    write_events(STAGEA / "tipzone.hepmc", tip_events)
    np.savez_compressed(STAGEA / "fixed.npz", index=np.array(index), n_events=n_total,
                        edep=np.concatenate(edep),
                        **{f"cx_{k}": np.array(v) for k, v in cx.items()})
    e_tip = sum(p["e"] - p["m"] for t in tip_events for p in t["particles"])
    print(f"stage A: {n_total} events, {len(tip_events)} send particles into the tip zone "
          f"({sum(len(t['particles']) for t in tip_events)} particles, {e_tip / 1e6:.1f} TeV); "
          f"{len(cx['event'])} direct detector crossings")


# ------------------------------------------------------------------ stage B
def split_tipzone(n_chunks, n_events=None):
    """Chunks of the tip-zone replay file restricted to source events < n_events."""
    fixed = np.load(STAGEA / "fixed.npz")
    index = fixed["index"]
    keep = index < (n_events or int(fixed["n_events"]))
    events = [e for e, k in zip(read_events(STAGEA / "tipzone.hepmc"), keep) if k]
    idx = index[keep]
    tag = f"n{n_events}" if n_events else "all"
    out = STAGEA / f"chunks_{tag}_{n_chunks}"
    out.mkdir(exist_ok=True)
    parts = np.array_split(np.arange(len(events)), n_chunks)
    chunks = []
    for k, ii in enumerate(parts):
        p = out / f"tip{k}.hepmc"
        if not p.exists():   # atomic: parallel candidates must never see a partial file
            tmp = p.with_suffix(f".tmp{os.getpid()}")
            write_events(tmp, [events[i] for i in ii])
            os.replace(tmp, p)
        chunks.append((p, idx[ii]))
    return chunks


def evaluate_tip(tip: shape.Tip, workdir, n_events=None, n_chunks=1, seed=7, jobs=1,
                 black=False, tip_material="Tungsten_Alloy"):
    """Stage B for one candidate; returns the full-simulation-like record
    (cx_* arrays over ALL leak, stage A + B, and edep) for events < n_events."""
    workdir = Path(workdir)
    res_path = workdir / "result.npz"
    if res_path.exists():
        return dict(np.load(res_path, allow_pickle=True))
    fixed = dict(np.load(STAGEA / "fixed.npz"))
    n = n_events or int(fixed["n_events"])
    chunks = split_tipzone(n_chunks, n_events)
    gd = shape.gdml(tip, tip_material=tip_material)
    # black=True: the tips are perfect absorbers -- a track touching one is
    # stopped (recorded with status 101/102, not counted): the floor any tip
    # shape could reach with this outer surface
    exit_vol = ["Detector", "TipW_right", "TipW_left"] if black else "Detector"
    tasks = []
    for k, (chunk, idx) in enumerate(chunks):
        d = workdir / f"c{k}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "tip.gdml").write_text(gd)
        if not (d / chunk.name).exists():
            os.link(chunk, d / chunk.name)
        cfg = _cfg("tip.gdml", chunk.name, len(idx), seed + k, exit_vol)
        cfg["geant4"].update(EXTRA)
        tasks.append((d, idx, cfg))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda t: _gdmltp(t[2], t[0]), tasks))
    sel = fixed["cx_event"] < n
    keys = ("event", "pdg", "ke", "x", "y", "z", "px", "py", "pz", "t")
    # records collected before momenta were kept carry NaN for them
    cx = {k: [fixed[f"cx_{k}"][sel] if f"cx_{k}" in fixed else np.full(sel.sum(), np.nan)]
          for k in keys}
    edep = fixed["edep"][:n].copy()
    for d, idx, _ in tasks:
        ed = ev._edep(d / "run")
        edep[idx] += ed
        for e in read_events(d / "run" / "out.hepmc"):
            parts = [p for p in e["particles"] if abs(p["pdg"]) not in NEUTRINOS]
            src = idx[e["number"]]
            cx["event"].append(np.full(len(parts), src))
            cx["pdg"].append(np.array([p["pdg"] for p in parts], dtype=int))
            cx["ke"].append(np.array([p["e"] - p["m"] for p in parts]))
            for c in ("x", "y", "z", "px", "py", "pz", "t"):
                cx[c].append(np.array([p[c] for p in parts]))
        for f in (d / "run").glob("*.root"):
            f.unlink()
    out = {f"cx_{k}": np.concatenate(v) for k, v in cx.items()}
    out["edep"] = edep
    out["params"] = np.array(json.dumps(tip.to_dict()))
    np.savez_compressed(res_path, **out)
    return out


# ------------------------------------------------------------------ check
CHECK = {   # scan variants whose changes are all inside |z| < 1 m, as tips
    "k4geo": shape.Tip(),
    "tipbore_9mm": shape.Tip(r15=0.9, r30=0.9 - 0.6 * 15 / 85, r50=0.9 - 0.6 * 35 / 85,
                             r75=0.9 - 0.6 * 60 / 85),
    "lip_4mm": shape.Tip(r_mouth=0.4, r15=0.6),   # + a 6-10 cm flat: see below
    "tip_z10cm": shape.Tip(z_tip=10.0, r_mouth=1.0 + (0.6 - 1.0) * 4 / 9),
}


def check(n_events=1200):
    """Staged vs full simulation on the scan's first 1200 events."""
    import optimize
    rows = {}
    full_ref = [dict(np.load(WORK / "runs" / "n1200" / k / "result.npz", allow_pickle=True))
                for k in ("k4geo", "k4geo_seed2")]
    for name, tip in CHECK.items():
        if name == "lip_4mm":
            continue   # the lip has a flat 6-10 cm section the 7-point tip cannot draw
        st = evaluate_tip(tip, WORK / "staged_check" / name, n_events, n_chunks=4, jobs=4)
        full = dict(np.load(WORK / "runs" / "n1200" / name / "result.npz", allow_pickle=True))
        r = {}
        for key in ("E", "N_gamma", "N_neutron"):
            r[key] = ev.paired_ratio(full, st, n_events, key)
            r[key + "_vs_ref"] = (ev.paired_ratio(full_ref, st, n_events, key),
                                  ev.paired_ratio(full_ref, full, n_events, key))
        rows[name] = r
        print(name, {k: (round(v[0], 3), round(v[1], 3)) if not k.endswith("ref")
                     else tuple(round(x[0], 3) for x in v) for k, v in r.items()}, flush=True)
    (WORK / "staged_check.json").write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stageA":
        stage_a()
    elif cmd == "collect":
        collect_stage_a()
    elif cmd == "check":
        check()
