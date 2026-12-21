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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--events", type=int, default=1000)
    a = ap.parse_args()
    run(a.events)
