"""How far can the leak go down? Bounds and the remaining levers.

    python3 bounds.py run      # staged: black tips, tip materials; full: wider cone
    python3 bounds.py table

* black tips (staged): every track touching the tip tungsten at |z| < 1 m is
  absorbed and not counted. What is left is the floor for ANY tip shape with
  this outer surface: the back sections' leak and what reaches the detector
  without touching a tip.
* tip material (staged): the optimised tip (e030) in pure tungsten
  (19.3 g/cm3) or depleted uranium (19.05) instead of the 18 g/cm3 alloy.
* wider cone (full simulation, fresh decays): e030's bore inside a 12.5 or
  15 degree outer cone -- the acceptance trade.
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import nozzle as nzm  # noqa: E402
import shape  # noqa: E402
import staged  # noqa: E402

WORK = HERE / "work"
B = WORK / "bounds"


def e030():
    evals = json.loads((HERE / "results" / "bo_evals.json").read_text())
    return shape.Tip(**next(e for e in evals if e["tag"] == "e030")["tip"])


STAGED = {
    "black_k4geo": dict(tip="k4geo", black=True),
    "black_e030": dict(tip="e030", black=True),
    "e030_Wpure": dict(tip="e030", tip_material="Tungsten_Pure"),
    "e030_DU": dict(tip="e030", tip_material="Uranium_Depleted"),
}
ANGLES = (12.5, 15.0)


def run():
    staged.split_tipzone(4, None)
    tips = {"k4geo": shape.Tip(), "e030": e030()}
    for name, kw in STAGED.items():
        kw = dict(kw)
        tip = tips[kw.pop("tip")]
        print(name, flush=True)
        staged.evaluate_tip(tip, B / name, None, n_chunks=4, jobs=4, **kw)
    chunks, _, _ = ev.split_source(WORK / "source2" / "source.hepmc", 4, WORK / "chunks_s2")
    for a in ANGLES:
        print(f"angle {a}", flush=True)
        nz = shape.TipNozzle(e030(), f"e030 in a {a} deg cone", back=nzm.Nozzle(angle_deg=a))
        ev.evaluate(nz.validate(), chunks, B / f"angle{a}")


def table():
    out = {}
    # staged: against the staged runs of the same tips (BO reference = k4geo, e030 eval)
    fixed = np.load(staged.STAGEA / "fixed.npz")
    n = int(fixed["n_events"])
    ref = dict(np.load(staged.WORK / "bo" / "ref_k4geo" / "result.npz", allow_pickle=True))
    e = dict(np.load(staged.WORK / "bo" / "e030" / "result.npz", allow_pickle=True))
    for name in ["e030_staged", *STAGED]:
        p = B / name / "result.npz"
        r = e if name == "e030_staged" else (dict(np.load(p, allow_pickle=True)) if p.exists() else None)
        if r is None:
            continue
        out[name] = {q: ev.paired_ratio(ref, r, n, q) for q in ("N", "N_gamma", "N_neutron", "E")}
    # full, fresh decays: against k4geo full on the same events
    meta = json.loads((WORK / "source2" / "source.json").read_text())
    chunks, e_in, _ = ev.split_source(WORK / "source2" / "source.hepmc", 4, WORK / "chunks_s2")
    n2 = len(e_in)
    k4 = dict(np.load(WORK / "runs_fresh" / "k4geo" / "result.npz", allow_pickle=True))
    for name, p in [("e030_full", WORK / "runs_fresh" / "bo_best"),
                    *[(f"angle{a}", B / f"angle{a}") for a in ANGLES]]:
        if (p / "result.npz").exists():
            r = dict(np.load(p / "result.npz", allow_pickle=True))
            out[name] = {q: ev.paired_ratio(k4, r, n2, q) for q in ("N", "N_gamma", "N_neutron", "E")}
    for k, v in out.items():
        print(f"{k:14s} " + "  ".join(f"{q} {v[q][0]:.3f}+-{v[q][1]:.3f}" for q in v))
    (WORK / "table_bounds.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else table()
