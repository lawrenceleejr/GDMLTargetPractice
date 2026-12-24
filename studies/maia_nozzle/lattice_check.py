"""Does the gain depend on the lattice? k4geo against a best shape with the first
source of this study (ff_source.py): a plain matched triplet to 40 m with 6-15 cm
open bores, other gradients, no chicane and no straight. Nothing in the search
used it. Full simulation, no thinning.

    python3 lattice_check.py run s017_pipe      # work/runs_lattice/{k4geo,s017_pipe}
    python3 lattice_check.py table s017_pipe    # results/lattice_check.json
"""
import json
import sys

import numpy as np

import evaluate as ev
import layers as L
import occupancy as occ
import winner as w

SRC, OUT, N = L.WORK / "source" / "source.hepmc", L.WORK / "runs_lattice", 1000


def run(name):
    ch, _, _ = ev.split_source(SRC, 4, L.WORK / f"chunks_lattice_n{N}", N)
    for k in ("k4geo", name):
        ev.evaluate(w.BoreNozzle(k).validate(), ch, OUT / k, mesh=False)
        print(k, "done", flush=True)


def table(name):
    # the times: this source starts at the decay, so the bunch's own flight time comes off per event
    t = occ.bunch_times(SRC, N)
    b = np.random.default_rng(3).poisson(1.0, (400, N)).astype(np.float32)
    pe = {k: w.at_detector(dict(np.load(OUT / k / "result.npz", allow_pickle=True)), t, N) for k in ("k4geo", name)}
    f = L.HERE / "results" / "lattice_check.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    out[name] = {q: [float(v.sum() / N), float(pe[name][q].sum() / N), float(pe[name][q].sum() / v.sum()),
                     float(((b @ pe[name][q]) / (b @ v)).std())] for q, v in pe["k4geo"].items()}
    f.write_text(json.dumps(out, indent=1))
    print({q: [round(x, 4) for x in v] for q, v in out[name].items()})


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]](sys.argv[2])
