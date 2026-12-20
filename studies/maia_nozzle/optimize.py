"""Drive the nozzle optimisation: run variants against the common source and
tabulate what each radiates into the detector, paired against k4geo.

    python3 optimize.py run  --stage scan  --events 1200     # one-at-a-time scan
    python3 optimize.py run  --stage final --events 0        # 0 = whole source
    python3 optimize.py table --stage scan

Every variant obeys the same hard constraints (nozzle.Nozzle.validate): the
bore never cuts into the 5-sigma beam stay-clear or below the 3 mm k4geo
aperture. Variants that change the OUTER surface change the detector's
acceptance and are reported as a trade-off, not as candidates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from nozzle import Nozzle, stay_clear  # noqa: E402

def bore(*pts):
    return [tuple(map(float, p)) for p in pts]


K = Nozzle()
B0 = K.bore            # [(6,1),(15,0.6),(100,0.3),(595,1.78)]

# --------------------------------------------------------------- variant sets
SCAN = {
    "k4geo": K,
    # bore just behind the tip (where the downstream nozzle is struck)
    "tipbore_3mm": Nozzle(bore=bore((6, 1.0), (15, 0.3), (100, 0.3), (595, 1.78)),
                          label="bore 3 mm at z=15 cm"),
    "tipbore_9mm": Nozzle(bore=bore((6, 1.0), (15, 0.9), (100, 0.3), (595, 1.78)),
                          label="bore 9 mm at z=15 cm"),
    "tipbore_12mm": Nozzle(bore=bore((6, 1.0), (15, 1.2), (100, 0.3), (595, 1.78)),
                           label="bore 12 mm at z=15 cm"),
    # where the 3 mm waist sits
    "waist_50cm": Nozzle(bore=bore((6, 1.0), (15, 0.6), (50, 0.3), (100, 0.3), (595, 1.78)),
                         label="waist from z=50 cm"),
    # (the waist moved to z = 2 m is round 2's shadow_R6)
    # where the nozzle starts
    "tip_z10cm": Nozzle(z_tip=10.0, r_tip=1.0 + np.tan(np.radians(10)) * 4.0,
                        bore=bore((10, 0.8222), (15, 0.6), (100, 0.3), (595, 1.78)),
                        label="tip at z=10 cm"),
    "tip_z4cm": Nozzle(z_tip=4.0, r_tip=1.0 - np.tan(np.radians(10)) * 2.0,
                       bore=bore((4, 0.6473), (15, 0.6), (100, 0.3), (595, 1.78)),
                       label="tip at z=4 cm"),
    # layering behind z = 1 m
    "liner_none": Nozzle(liner_scale=0.0, label="no BCH2 liner (all W)"),
    "liner_x2": Nozzle(liner_scale=2.0, label="BCH2 liner x2"),
    "clad_8cm": Nozzle(clad_t=8.0, label="W cladding 8 cm"),
    # the acceptance trade-off (outer surface moves)
    "angle_8deg": Nozzle(angle_deg=8.0, label="outer cone 8 deg"),
    "angle_12deg": Nozzle(angle_deg=12.0, label="outer cone 12 deg"),
}

STAGES = {"scan": SCAN}
# Geant4 seed per variant (default 7); a different seed on the SAME geometry
# and events measures the shower-only spread a paired ratio cannot cancel.
SEEDS = {}


def load_stage2_sets():
    """Further rounds are defined in rounds.py (written after the scan)."""
    try:
        import rounds
        STAGES.update(rounds.STAGES)
        SEEDS.update(getattr(rounds, "SEEDS", {}))
    except ImportError:
        pass
    allv = {}
    for name, st in STAGES.items():
        if name != "all":
            allv.update(st)
    STAGES["all"] = allv


def _tag(n_events, first=0):
    base = f"n{n_events}" if n_events else "all"
    return base if not first else f"from{first}_{base}"


def run(stage, n_events, work, jobs=4, first=0):
    load_stage2_sets()
    work = Path(work)
    src = work / "source" / "source.hepmc"
    meta = json.loads((work / "source" / "source.json").read_text())
    tag = _tag(n_events, first)
    chunks, e_in, origin = ev.split_source(src, jobs, work / f"chunks_{tag}", n_events or None,
                                           first=first)
    for name, nz in STAGES[stage].items():
        d = work / "runs" / tag / name
        if (d / "result.npz").exists():
            continue
        t = time.time()
        print(f"[{stage}] {name}: {nz.label}", flush=True)
        ev.evaluate(nz.validate(), chunks, d, jobs=jobs, seed=SEEDS.get(name, 7))
        print(f"   done in {time.time() - t:.0f} s", flush=True)
    return table(stage, n_events, work, first)


def table(stage, n_events, work, first=0):
    load_stage2_sets()
    work = Path(work)
    meta = json.loads((work / "source" / "source.json").read_text())
    tag = _tag(n_events, first)
    chunks, e_in, origin = ev.split_source(work / "source" / "source.hepmc", 4,
                                           work / f"chunks_{tag}", n_events or None, first=first)
    n = len(e_in)
    # decays represented by these events (FF decays that sent nothing to the
    # nozzle are not in the source, but are in the normalisation)
    n_decays = n * meta["n_decays"] / meta["n_events"]
    # reference: every k4geo run on these events (different Geant4 seeds),
    # averaged event by event
    base = [dict(np.load(p / "result.npz", allow_pickle=True))
            for p in sorted((work / "runs" / tag).glob("k4geo*")) if (p / "result.npz").exists()]
    rows = {}
    for name, nz in STAGES[stage].items():
        p = work / "runs" / tag / name / "result.npz"
        if not p.exists():
            continue
        if name.endswith("_seed2") and stage == "final":
            continue
        r = [dict(np.load(p, allow_pickle=True))]
        p2 = work / "runs" / tag / (name + "_seed2") / "result.npz"
        if stage == "final" and p2.exists():
            r.append(dict(np.load(p2, allow_pickle=True)))   # seeds averaged
        s = ev.summary(r, n, n_decays)
        row = {"label": nz.label, "acceptance_deg": nz.acceptance_deg(),
               "W_litres": nz.tungsten_volume_l(), **s}
        for key in ("E", "N", "N_gamma", "N_neutron", "N_e", "E_gamma", "E_neutron"):
            row[f"ratio_{key}"], row[f"ratio_{key}_err"] = ev.paired_ratio(base, r, n, key)
        row["E_in_per_decay"] = float(e_in.sum() / n_decays)
        rows[name] = row
    out = work / f"table_{stage}_{tag}.json"
    out.write_text(json.dumps(rows, indent=1))
    hdr = (f"{'variant':14s} {'accept':>6s} {'E_leak/decay':>14s} {'ratio':>12s} "
           f"{'N_gamma':>12s} {'ratio':>12s} {'N_n':>11s} {'ratio':>12s}")
    print(f"{n} events = {n_decays:.0f} decays")
    print(hdr)
    for k, r in rows.items():
        print(f"{k:14s} {r['acceptance_deg']:6.2f} {r['E']:7.1f}+-{r['E_err']:5.1f} "
              f"{r['ratio_E']:5.2f}+-{r['ratio_E_err']:4.2f} "
              f"{r['N_gamma']:6.1f}+-{r['N_gamma_err']:4.1f} "
              f"{r['ratio_N_gamma']:5.2f}+-{r['ratio_N_gamma_err']:4.2f} "
              f"{r['N_neutron']:5.1f}+-{r['N_neutron_err']:4.1f} "
              f"{r['ratio_N_neutron']:5.2f}+-{r['ratio_N_neutron_err']:4.2f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("--stage", default="scan")
    ap.add_argument("--events", type=int, default=1200)
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--first", type=int, default=0, help="skip this many (shuffled) source events")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.stage, a.events, a.work, a.jobs, a.first)
    else:
        table(a.stage, a.events, a.work, a.first)


def markdown(rows, ref_label="k4geo"):
    """README table from table() rows: paired ratios to the k4geo reference."""
    out = ["| variant | hidden angle [deg] | W per nozzle [l] | energy | photons | neutrons |",
           "|---|---|---|---|---|---|"]
    for k, r in rows.items():
        f = lambda key: f"{r[f'ratio_{key}']:.2f} ± {r[f'ratio_{key}_err']:.2f}"
        out.append(f"| {r['label']} | {r['acceptance_deg']:.1f} | {r['W_litres']:.0f} | "
                   f"{f('E')} | {f('N_gamma')} | {f('N_neutron')} |")
    return "\n".join(out)
