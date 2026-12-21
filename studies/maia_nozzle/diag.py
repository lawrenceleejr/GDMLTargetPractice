"""Provenance of what leaks: full simulation with /analysis/exitInfo, so each
particle entering the detector carries where its track was born, by which
process, in which volume, and which volume it left.

    python3 diag.py run  --events 1000
    python3 diag.py report
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import shape  # noqa: E402

WORK = HERE / "work"


def designs():
    evals = json.loads((HERE / "results" / "bo_evals.json").read_text())
    e030 = shape.Tip(**next(e for e in evals if e["tag"] == "e030")["tip"])
    return {"k4geo": shape.TipNozzle(shape.Tip(), "k4geo"),
            "e030": shape.TipNozzle(e030, "optimised e030")}


def run(n):
    chunks, _, _ = ev.split_source(WORK / "source2" / "source.hepmc", 4,
                                   WORK / f"chunks_s2_n{n}", n)
    for name, nz in designs().items():
        ev.evaluate(nz.validate(), chunks, WORK / "diag" / name, info=True, keep=False)


def load(name):
    import csv
    rows = []
    for d in sorted((WORK / "diag" / name).glob("c*")):
        with open(d / "run" / "leak_info.csv") as f:
            rows += [r for r in csv.DictReader(f) if abs(int(r["pdg"])) not in (12, 14, 16)]
    return rows


def report(name, n_decays):
    """Tables of what leaks, by where and how it was born."""
    import collections
    rows = load(name)
    C = 29.9792458
    out = {}
    def tab(key, sel=lambda r: True, top=8):
        cnt = collections.Counter(key(r) for r in rows if sel(r))
        return [(k, round(v / n_decays, 2)) for k, v in cnt.most_common(top)]
    gam = lambda r: int(r["pdg"]) == 22
    neu = lambda r: int(r["pdg"]) == 2112
    side = lambda r: "down" if float(r["z_mm"]) > 0 else "up"
    def where(r):
        z = abs(float(r["z_mm"])) / 10
        return side(r) + (" pipe" if z < 14 else " tip-cone" if z < 100 else " back")
    def vz(r):
        z = float(r["vz_mm"]) / 10
        edges = [-600, -100, -50, -20, -5, 5, 20, 50, 100, 600]
        for a, b in zip(edges, edges[1:]):
            if a <= z < b:
                return f"{a}..{b} cm"
        return "outside"
    def depth(r):   # how far inside the outer surface the photon was born
        z = abs(float(r["vz_mm"])) / 10
        rv = (float(r["vx_mm"]) ** 2 + float(r["vy_mm"]) ** 2) ** 0.5 / 10
        if z < 6 or z > 100:
            return "n/a"
        d = shape.r_out(z) - rv
        return "<0.5 cm" if d < 0.5 else "0.5-2 cm" if d < 2 else "2-5 cm" if d < 5 else ">5 cm"
    out["photons_by_exit"] = tab(where, gam)
    out["photons_by_creator"] = tab(lambda r: r["creator"], gam)
    out["photons_by_vertex_volume"] = tab(lambda r: r["vertex_volume"], gam)
    out["photons_by_vertex_z"] = tab(vz, gam, 12)
    out["photons_born_in_tip_by_depth"] = tab(depth, gam)
    out["photons_ke_quantiles_MeV"] = list(np.round(np.quantile(
        [float(r["ke_MeV"]) for r in rows if gam(r)], [0.1, 0.5, 0.9, 0.99]), 3))
    out["neutrons_by_exit"] = tab(where, neu)
    out["neutrons_by_creator"] = tab(lambda r: r["creator"], neu)
    out["all_by_pdg"] = tab(lambda r: r["pdg"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--events", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.events)
    else:
        meta = json.loads((WORK / "source2" / "source.json").read_text())
        n_dec = a.events * meta["n_decays"] / meta["n_events"]
        rep = {k: report(k, n_dec) for k in designs()}
        (WORK / "diag_report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))


