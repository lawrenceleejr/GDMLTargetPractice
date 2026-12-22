"""Main-detector occupancy with the real upstream tungsten and MAIA's field:
each nozzle in work/runs_ir_maps against k4geo (occupancy.py's proxies).

    python3 main_detector.py            # results/main_detector.json
"""
import json
import sys

import numpy as np

import evaluate as ev
import layers as L
import occupancy as occ

RUNS = L.WORK / "runs_ir_maps"


def main():
    ch, _, _ = L.chunks()
    n = sum(c[2] for c in ch)
    t = occ.bunch_times(L.SRC / "source.hepmc")
    meta = json.loads((L.SRC / "source.json").read_text())
    pe, energy = {}, {}
    for name in ("k4geo", "e030", "slots", "cavity"):
        d = RUNS / name
        if all((d / f"c{k}" / "run" / "leak.hepmc").exists() for k in range(4)) and (
                (d / "result.npz").exists() or (d / "c3" / "mesh").exists()):
            rec = occ.from_leak_files(d, ch)
            pe[name] = occ.per_event(rec, t, n)
            energy[name] = np.bincount(rec["cx_event"].astype(int), rec["cx_ke"], minlength=n)
    ref = pe["k4geo"]
    per = 1 / meta["n_decays"]
    out = {"k4geo_per_decay": {k: float(ref[k].sum() * per) for k in occ.KEYS},
           "k4geo_per_crossing": {k: float(ref[k].sum() * per * meta["decays_per_bunch"])
                                  for k in occ.KEYS}, "ratio_to_k4geo": {}}
    print("k4geo per decay", {k: round(v, 3) for k, v in out["k4geo_per_decay"].items()})
    print("k4geo per crossing (one beam)", {k: f"{v:.3g}" for k, v in out["k4geo_per_crossing"].items()})
    q = np.sort(ref["trk_total"])[::-1]
    print(f"tracker: top 10 of {n} events carry {100 * q[:10].sum() / q.sum():.0f}%")
    for name in pe:
        r = occ.compare(ref, pe[name])
        r["energy"] = (float(energy[name].sum() / energy["k4geo"].sum()), None)
        out["ratio_to_k4geo"][name] = r
        print(name, {k: f"{v[0]:.2f}" + (f"+-{v[1]:.2f}" if v[1] is not None else "") for k, v in r.items()})
    (L.HERE / "results" / "main_detector.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
