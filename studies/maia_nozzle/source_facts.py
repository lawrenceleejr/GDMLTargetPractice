"""Where the decays, the energy and the hits come from: results/source_facts.json, for the slides.

    python3 source_facts.py
"""
import json
from pathlib import Path

import numpy as np

import ir_source
import ir_v08
import pool as P
from hepmc_io import read_events

HERE = Path(__file__).resolve().parent
EDGES = [0.06, 5.96, 14.7, 33.2, 44.0, 69.0, 161.3]          # nozzle, first three quads, IQD1, IQF2, chicane, straight
LABELS = ["inside the nozzle", "first three quads", "IQD1 quads", "IQF2 quads", "chicane dipoles", "straight"]

d = np.load(HERE / "work/source_ir/decays.npz")
m = json.loads((HERE / "results/source_ir.json").read_text())
n = m["n_decays"]
s_ev = d["s_of_event"]                                       # per event of source.hepmc (decays that send anything)
near = s_ev < ir_source.S_IFACE
out = {"n": n, "edges": EDGES, "labels": LABELS, "decays_per_bunch_per_m": m["decays_per_bunch_per_m"]}
s, e, r = d["s"], d["e_electron"], d["e_reach"]
e_near = [sum(p["e"] for p in x["particles"]) for x, k in zip(read_events(HERE / "work/source_ir/source.hepmc"), near) if k]
S, E, R = np.r_[s, s_ev[near]], np.r_[e, e_near], np.r_[r, e_near]
h = lambda v, w: [float(x) for x in np.histogram(v, EDGES, weights=w)[0]]
out["made_TeV"], out["reach_TeV"], out["decays"] = h(S, E / 1e6), h(S, R / 1e6), h(S, np.ones(len(S)))
fine = np.linspace(0, 162, 82)
out["fine"] = {"edges": fine.tolist(), "made": np.histogram(S, fine, weights=E / 1e6)[0].tolist(), "reach": np.histogram(S, fine, weights=R / 1e6)[0].tolist()}

# the hits, by the place of the decay
q = np.load(P.OUT / "pool.npz")
for name in ("k4geo", "s017", "22c", "n10y"):
    a = P.score(P.OUT / "std" / name)
    np_ = len(a["p"]["ecal_n"])
    out[name] = {k: (np.array(h(q["s"][:np_], a["scale"] * a["p"][k])) + np.array(h(s_ev[:len(a["r"][k])], a["r"][k]))).tolist()
                 for k in ("trk_total", "ecal_n")}
    print(name, {k: (np.array(v) / sum(v)).round(3).tolist() for k, v in out[name].items()})

# what crosses the nozzle's end face
kind = {}
for x, k in zip(read_events(HERE / "work/source_ir/source.hepmc"), near):
    if not k:
        for p in x["particles"]:
            kind.setdefault({22: "photon", 11: "electron", 2112: "neutron"}.get(abs(p["pdg"]), "other"), []).append(
                (p["e"] - p["m"], np.hypot(p["x"], p["y"]) / 10))
bins = np.logspace(-2, 7, 46)
out["spec_edges"] = bins.tolist()
for k, v in kind.items():
    v = np.array(v)
    out[k] = {"per_decay": len(v) / n, "GeV_per_decay": float(v[:, 0].sum() / n / 1e3), "median_MeV": float(np.median(v[:, 0])),
              "share_in_bore": float((v[:, 1] < 1.78).mean()), "energy_in_bore": float(v[v[:, 1] < 1.78, 0].sum() / v[:, 0].sum()),
              "per_decay_above_GeV": float((v[:, 0] > 1e3).sum() / n),
              "spec": (np.histogram(v[:, 0], bins)[0] / n / 0.2).tolist()}          # per decay and decade
    print(k, {a: round(b, 4) for a, b in out[k].items() if a != "spec"})
out["made_spec"] = (np.histogram(E, bins)[0] / n / 0.2).tolist()
out["made_mean_TeV"], out["made_quantiles_TeV"] = float(E.mean() / 1e6), np.quantile(E / 1e6, [.1, .5, .9]).tolist()
ir = ir_v08.region()
out["magnets"] = [{"name": x.name, "s0": x.s0, "s1": x.s1, "r0": x.r0, "r1": x.r1, "coil": x.coil, "strength": x.strength, "kind": x.kind,
                   "liner_out": x.coil - ir_v08.T_INS - ir_v08.T_COLD - ir_v08.T_VAC} for x in ir.magnets]
z = np.linspace(0.5, 160, 320)
out["beam5"] = [[float(v), float(500 * np.sqrt(ir_source.fo.EPS * max(ir.twiss(v, p)[0] for p in "xy")))] for v in z]     # cm
for l, a, b in zip(LABELS, out["made_TeV"], out["reach_TeV"]):
    print(f"{l:20s} made {a:6.0f} TeV, reaches the nozzle {b:5.0f} TeV ({b / a:.2f})")
print("mean, quantiles TeV", out["made_mean_TeV"], out["made_quantiles_TeV"], "all", sum(out["reach_TeV"]) / sum(out["made_TeV"]))
(HERE / "results/source_facts.json").write_text(json.dumps(out))
