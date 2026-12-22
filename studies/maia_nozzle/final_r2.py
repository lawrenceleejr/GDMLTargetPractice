"""Validate the round-2 optimum with the full simulation on fresh decays
(FTFP_BERT, the 1982 events of work/source2, the same events for every
design), next to k4geo and e030, with the standard figures: emerging
spectra and r-z energy-deposition maps (standard_figs.py).

    python3 final_r2.py run
    python3 final_r2.py run_extra  # r019, the other round-2 trade-off
    python3 final_r2.py table      # results/final_fresh.json + figures final_*
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import hp_check  # noqa: E402
import occupancy as occ  # noqa: E402

WORK = HERE / "work"
RUNS = WORK / "runs_final"
SRC = WORK / "source2"
LABELS = {"k4geo": "k4geo", "e030": "e030", "round2": "round 2", "r019": "r019"}
# r019: the round-2 point with the opposite trade-off (fewest ECAL hits,
# neutrons and particles on the subset, but tracker 0.56); run after the
# queue with `run_extra`, and tabled only when its result exists.
EXTRA = ("r019",)


def _from_evals(tag):
    import round2
    e = json.loads((round2.R2 / "evals.json").read_text())
    e = e if isinstance(e, list) else e.get("evals", e)
    t = next(d for d in e if d["tag"] == tag)["tip"]
    tip = round2.Tip2(t["z_tip"], t["r_mouth"], tuple(t[f"r{z:g}"] for z in round2.Z_CTRL))
    return hp_check.Round2Nozzle(tip, f"round-2 {tag}")


def designs(extra=False):
    d = hp_check.designs(with_round2=True)
    out = {k: d[k] for k in LABELS if k in d}
    if extra:
        out = {k: _from_evals(k) for k in EXTRA}
    return out


def run_extra():
    ch, _, _ = chunks()
    for name, nz in designs(extra=True).items():
        print(name, flush=True)
        ev.evaluate(nz.validate(), ch, RUNS / name)


def chunks():
    return ev.split_source(SRC / "source.hepmc", 4, WORK / "chunks_s2")


def run():
    ch, _, _ = chunks()
    for name, nz in designs().items():
        print(name, flush=True)
        ev.evaluate(nz.validate(), ch, RUNS / name)


def table():
    import standard_figs
    meta = json.loads((SRC / "source.json").read_text())
    _, e_in, _ = chunks()
    n = len(e_in)
    n_dec = n * meta["n_decays"] / meta["n_events"]
    tbx = occ.bunch_times(SRC / "source.hepmc")
    keys = [k for k in LABELS if (RUNS / k / "result.npz").exists()]
    res = {k: dict(np.load(RUNS / k / "result.npz", allow_pickle=True)) for k in keys}
    ref = res["k4geo"]
    oref = occ.per_event(ref, tbx, n)
    out = {}
    for k, r in res.items():
        row = {q: ev.paired_ratio(ref, r, n, q) for q in ("N", "N_gamma", "N_neutron", "E")}
        o = occ.per_event(r, tbx, n)
        row["occupancy"] = occ.compare(oref, o)
        row["per_decay"] = {q: float(o[q].sum() / n_dec) for q in occ.KEYS}
        row["per_decay_leak"] = ev.summary(r, n, n_dec)
        out[k] = row
        c = row["occupancy"]
        print(f"{k:8s} tracker {c['trk_total'][0]:.2f}+-{c['trk_total'][1]:.2f}  "
              f"ECAL n {c['ecal_n'][0]:.2f}+-{c['ecal_n'][1]:.2f}  "
              f"ECAL E {c['ecal_E'][0]:.2f}  all {row['N'][0]:.2f}  "
              f"photons {row['N_gamma'][0]:.2f}  neutrons {row['N_neutron'][0]:.2f}  "
              f"energy {row['E'][0]:.2f}", flush=True)
    (HERE / "results" / "final_fresh.json").write_text(json.dumps(out, indent=1, default=float))
    for p in standard_figs.make([(LABELS[k], RUNS / k) for k in keys], n_dec, "final"):
        print(p)
    return out


if __name__ == "__main__":
    {"run": run, "run_extra": run_extra, "table": table}[sys.argv[1]]()
