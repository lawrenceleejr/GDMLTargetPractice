"""Many more of the decays that make the hits.

Three quarters of the necked tip's hits come from the few hard electrons (181 above
100 GeV in 2000 decays) that fly from their decay to the nozzle's last 2 m
without touching anything. That flight needs no shower simulation, so here is
a pool of FACTOR times more decays, tracked by Geant4 through the v0.8 magnets
with black walls (synchrotron radiation on), then straight through the k4geo
bore to z = -2 m. Everything else that arrives at 2 m comes from the
2000 fully simulated decays, minus its electrons above 100 GeV.

    python3 pool.py make                     # work/pool: pool.hepmc, rest.hepmc
    python3 pool.py run std b024 ...         # shapes of waist.py, work/pool/<physics>/<name>
    python3 pool.py table std                # results/pool_<physics>.json
    POOL_N=0 python3 pool.py run std ...; python3 pool.py unseen std     # the half never searched on

Hits = rest + pool / FACTOR, per 2000 decays; errors from resampling the decays
of each part, the same ones for every shape.
"""
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import boost
import collimate as col
import ff_optics as fo
import ff_source as ffs
import hotspots as hs
import occupancy as occ
import ir_source
import ir_v08
import staged
from hepmc_io import read_events, write_events

r2 = col.r2
OUT = r2.WORK / "pool"
FACTOR, S_MAX, SEED = 20, 50.0, 4711         # no electron above 100 GeV comes from beyond 45 m
HARD = 1e5                                   # MeV
N_POOL = int(os.environ.get("POOL_N", 1600))  # electrons per shape while screening; 0: all
NPIECE = 200                                 # pool electrons per piece
KEYS = boost.KEYS


def make(jobs=4):
    OUT.mkdir(exist_ok=True)
    src = json.loads((r2.SRC / "source.json").read_text())
    per_m = src["n_decays"] / (src["s_range_m"][1] - src["s_range_m"][0])
    rng = np.random.default_rng(SEED)
    ir = ir_v08.region()
    S0 = ir_source.S_IFACE + 0.02
    far = ir_v08.decay_electrons(ir, rng.poisson(FACTOR * per_m * (S_MAX - S0)), S0, S_MAX, rng)
    near = fo.decay_electrons(ir, rng.poisson(FACTOR * per_m * (S0 - 2.0)), 2.0, S0, rng)
    text, fields = ir_source.geometry(ir)
    walls = [m.name + p for m in ir.magnets for p in ("Liner", "MaskA", "MaskB")] + ["StraightLiner"]
    hits = []

    def track(j, idx):
        d = OUT / f"lattice{j}"
        d.mkdir(exist_ok=True)
        fo.write_hepmc(d / "primaries.hepmc", {k: v[idx] for k, v in far.items()}, 0)
        (d / "ir.gdml").write_text(text)
        cfg = ir_source.config(ir, fields, "primaries.hepmc", len(idx), SEED + j)
        cfg["geant4"].pop("region_cuts")
        cfg["geant4"].update(exit_volume=["Interface", *walls])      # black: whatever touches a wall stops
        (d / "cfg.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        ffs.run_gdmltp(d / "cfg.yaml", d / "run", d / "run.log")
        got = []
        for e in read_events(d / "run" / "interface.hepmc"):
            got += [(p, far["s"][idx[e["number"]]]) for p in e["particles"]
                    if p["pdg"] == 11 and p["e"] > HARD and abs(p["z"] + 1e3 * (ir_source.S_IFACE + 0.01)) < 11]
        return got
    with ThreadPoolExecutor(jobs) as pool:
        for g in pool.map(lambda a: track(*a), enumerate(np.array_split(np.arange(len(far["E"])), jobs))):
            hits += g
    hits = [({**p, "t": p["t"] + ir_source.T_IP - s / ir_source.C_M_NS}, s) for p, s in hits]
    print(f"{len(far['E'])} decays beyond the nozzle, {len(hits)} electrons above 100 GeV reach it unscathed")
    for i in np.flatnonzero(1e3 * near["E"] > HARD):
        hits.append(({"pdg": 11, "px": 1e3 * near["px"][i], "py": 1e3 * near["py"][i], "pz": 1e3 * near["pz"][i],
                      "e": 1e3 * near["E"][i], "m": 0.51099895, "x": near["x"][i], "y": near["y"][i],
                      "z": near["z"][i], "t": ir_source.T_IP - near["s"][i] / ir_source.C_M_NS}, near["s"][i]))
    keep = []
    for p, s in hits:                        # straight on through the k4geo bore to 2 m
        z = np.linspace(p["z"], -2000 + 1e-3, 400)
        x, y = p["x"] + p["px"] / p["pz"] * (z - p["z"]), p["y"] + p["py"] / p["pz"] * (z - p["z"])
        if (np.hypot(x, y) / 10 < [r2.K4.r_bore(min(-v / 10, 595.0)) for v in z]).all():
            path = np.hypot(np.hypot(x[-1] - x[0], y[-1] - y[0]), z[-1] - z[0])
            keep.append(({**p, "x": x[-1], "y": y[-1], "z": z[-1], "t": p["t"] + path / 299.792458, "status": 1}, s))
    order = rng.permutation(len(keep))
    write_events(OUT / "pool.hepmc", [{"particles": [keep[i][0]]} for i in order])
    fx = np.load(r2.STAGEA / "fixed.npz")
    n_hard, rest, idx = 0, [], []
    old = []
    for i, e in zip(fx["index"], read_events(r2.STAGEA / "tipzone.hepmc")):
        q = [p for p in e["particles"] if not (p["pdg"] == 11 and p["e"] > HARD)]
        old += [p["e"] for p in e["particles"] if p["pdg"] == 11 and p["e"] > HARD]
        if q:
            rest.append({"particles": q}); idx.append(i)
    write_events(OUT / "rest.hepmc", rest)
    e = np.array([keep[i][0]["e"] for i in order])
    np.savez(OUT / "pool.npz", s=np.array([keep[i][1] for i in order]), e=e, rest_index=np.array(idx),
             n_rest=int(fx["n_events"]), old=np.array(old))
    print(f"{len(e)} cross 2 m, {e.sum() / 1e6:.0f} TeV: per 2000 decays {len(e) / FACTOR:.1f} and "
          f"{e.sum() / 1e6 / FACTOR:.0f} TeV; the full simulation has {len(old)} and {sum(old) / 1e6:.0f} TeV")


def pieces(n_pool=N_POOL):
    """[(name, file, source index per event)]; the pool in pieces of NPIECE electrons."""
    m = np.load(OUT / "pool.npz")
    n = min(n_pool or 10 ** 9, len(m["e"]))
    out, load = [], None
    for tag, path, ids, step in (("p", "pool.hepmc", np.arange(n), NPIECE), ("r", "rest.hepmc", m["rest_index"], 400)):
        for k, a in enumerate(range(0, len(ids), step)):
            f = OUT / "pieces" / f"{tag}{k}_{min(step, len(ids) - a)}.hepmc"
            if not f.exists():
                f.parent.mkdir(exist_ok=True)
                load = load if load and load[0] == path else (path, list(read_events(OUT / path)))
                write_events(f, load[1][a:a + step])
            out.append((f.stem, f, ids[a:a + step]))
    return out


def run(phys, tips, jobs=4, n_pool=N_POOL, out=None, seed=7, keep_lineage=True):
    os.environ["GDMLTP_IMAGE_GEANT4"] = boost.IMAGE
    ps = pieces(n_pool)
    for name, t in tips.items():
        t0, d = time.time(), (out or OUT / phys) / name
        text = r2.gdml(t.check())

        def one(a):
            k, (tag, f, ids) = a
            c = d / tag
            c.mkdir(parents=True, exist_ok=True)
            (c / "tip.gdml").write_text(text)
            if not (c / f.name).exists():
                os.link(f, c / f.name)
            kk = int(tag[1:].split("_")[0]) + (8 if tag[0] == "r" else 0)       # the piece's own seed
            cfg = staged._cfg("tip.gdml", f.name, len(ids), seed + kk, "Detector")
            cfg["geant4"].update(boost.extra(phys))
            staged._gdmltp(cfg, c)
            for x in [*(c / "run").glob("*.root"), *([] if keep_lineage else [c / "run" / "lineage.csv"])]:
                x.unlink(missing_ok=True)
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(one, enumerate(ps)))
        (d / "shape.json").write_text(json.dumps(t.to_dict()))
        print(f"{name} done in {time.time() - t0:.0f} s", flush=True)


def rests(name, phys="std", n=8, jobs=4):
    """The rest sample showered n times over (REPEAT i: seeds 100 i + piece), in
    <shape>/rest<i>/; the first shower is the r pieces of run() itself."""
    os.environ["GDMLTP_IMAGE_GEANT4"] = boost.IMAGE
    import waist
    d = OUT / phys / name
    text = r2.gdml((stored(name) if (d / "shape.json").exists() else waist.tip(name)).check())

    def one(a):
        i, k, (tag, f, ids) = a
        c = d / f"rest{i}" / tag
        c.mkdir(parents=True, exist_ok=True)
        (c / "tip.gdml").write_text(text)
        if not (c / f.name).exists():
            os.link(f, c / f.name)
        cfg = staged._cfg("tip.gdml", f.name, len(ids), 100 * i + k, "Detector")
        cfg["geant4"].update(boost.extra(phys))
        staged._gdmltp(cfg, c)
        for x in (c / "run").glob("*.root"):
            x.unlink()
    todo = [(i, k, p) for i in range(1, n + 1) for k, p in enumerate(q for q in pieces() if q[0][0] == "r")]
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, todo))


def score(d, n_pool=N_POOL):
    """{'p': per pool electron, 'r': per fully simulated decay} -> {key: hits}."""
    m = np.load(OUT / "pool.npz")
    n = {"p": min(n_pool or 10 ** 9, len(m["e"])), "r": int(m["n_rest"])}
    pe = {s: {k: np.zeros(n[s]) for k in KEYS} for s in n}
    more = [x for x in sorted(Path(d).glob("rest[0-9]*"))
            if all((x / t / "finished").exists() for t, _, _ in pieces() if t[0] == "r")]
    for tag, _, ids in pieces(n_pool):
        where = [Path(d)] + (more if tag[0] == "r" else [])          # the rest: the mean of all its showers
        for x in where:
            q = pd.read_csv(x / tag / "run" / "lineage_leaks.csv")
            if not len(q):
                continue
            rec = {f"cx_{a}": q[b].to_numpy() for a, b in boost.FIELDS.items()}
            one = occ.hits(rec, hs.T_IP)
            for k in KEYS:
                pe[tag[0]][k] += np.bincount(ids[q.event.to_numpy()], one[k] * q.weight.to_numpy() / len(where),
                                             minlength=n[tag[0]])
    pe["scale"] = len(m["e"]) / n["p"] / FACTOR
    return pe


def ratio(a, ref, n_boot=400):
    """{key: (hits per 2000 decays, ratio, error, own relative error)}."""
    rng = np.random.default_rng(3)
    out, b = {}, {s: rng.poisson(1.0, (n_boot, len(ref[s]["ecal_n"]))).astype(np.float32) for s in "pr"}
    for k in KEYS:
        tot = lambda x: x["r"][k].sum() + x["scale"] * x["p"][k].sum()
        bt = lambda x: b["r"] @ x["r"][k] + x["scale"] * (b["p"] @ x["p"][k])
        A, R = bt(a), bt(ref)
        out[k] = (float(tot(a)), float(tot(a) / tot(ref)), float((A / R).std()), float(A.std() / A.mean()))
    return out


def stored(name):
    """A shape of the search, as it was run in standard physics; NAME_pipe adds
    a 1 mm beryllium cone between the beam pipe's end and the trimmed tip."""
    import waist
    s = json.loads((OUT / "std" / name.removesuffix("_pipe") / "shape.json").read_text())
    if s.get("angle", 10.0) != 10.0 or "layered" in s:
        import narrow
        return narrow.stored(s, name)
    t = waist.Tip([tuple(p) for p in s["points"]], label=name)
    if s.get("lining") or s.get("material"):
        import round4
        t = round4.Tip(t.points, label=name, lining=s.get("lining"), material=s.get("material") or "Tungsten_Alloy")
    t.pipe_cone = 0.1 if name.endswith("_pipe") else 0
    return t


def best(n):
    """The n shapes with the lowest measured loss in the search's log."""
    d = json.loads((Path(r2.HERE) / "results" / "search_std.json").read_text())
    return sorted(d, key=lambda k: d[k]["loss"])[:n]


def table(phys, ref="b024"):
    recs = {d.name: score(d) for d in sorted((OUT / phys).iterdir()) if (d / "shape.json").exists()}
    out = {n: ratio(p, recs[ref]) for n, p in recs.items()}
    print(f"{phys}, {N_POOL or "all"} pool electrons: hits per 2000 decays, their ratio to {ref}, (own relative error)")
    for n in sorted(out, key=lambda n: out[n]["ecal_n"][1]):
        print(f"{n:16s}" + "  ".join(f"{k.replace('_total', ''):13s}{v[0]:8.1f} {v[1]:6.3f}+-{v[2]:.3f} ({v[3]:.2f})"
                                     for k, v in out[n].items() if k not in ("ecal_E", "trk_intime")))
    f = Path(r2.HERE) / "results" / f"pool_{phys}.json"
    f.write_text(json.dumps({n: {"shape": json.loads((OUT / phys / n / "shape.json").read_text()), "to_ref": v}
                             for n, v in out.items()}, indent=1))


def unseen(phys="std", ref="b024", n_seen=1600):
    """The electrons no shape was chosen on (needs runs with POOL_N=0): hits of
    the hard electrons only, seen half against unseen half."""
    n = len(np.load(OUT / "pool.npz")["e"])
    recs = {}
    for d in sorted((OUT / phys).iterdir()):
        if all((d / t / "finished").exists() for t, _, _ in pieces(0)):
            recs[d.name] = score(d, 0)
    out = {}
    for lab, cut in (("seen", slice(0, n_seen)), ("unseen", slice(n_seen, n)), ("all, with the rest", None)):
        def part(p):
            if cut is None:
                return p
            q = {k: v[cut] for k, v in p["p"].items()}
            return {"p": q, "r": {k: np.zeros(1) for k in KEYS}, "scale": n / len(q["ecal_n"]) / FACTOR}
        print(lab)
        for name, p in recs.items():
            v = out.setdefault(name, {})[lab] = {**ratio(part(p), part(recs[ref])),
                                                 "k4geo": ratio(part(p), part(recs["k4geo"])) if "k4geo" in recs else None}
            print(f"  {name:8s}" + "  ".join(f"{k} {v[k][0]:8.1f} {v[k][1]:6.3f}+-{v[k][2]:.3f}" + (
                f" [{v['k4geo'][k][1]:.4f}+-{v['k4geo'][k][2]:.4f}]" if v["k4geo"] else "")
                for k in ("trk_total", "ecal_n", "ecal_n_intime")))
    (Path(r2.HERE) / "results" / f"unseen_{phys}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "make":
        make()
    elif a[0] == "run":
        import waist
        names = [n for m in a[2:] for n in (best(int(m[4:])) if m.startswith("best") else [m])]
        run(a[1], {n: waist.tip(n) if n in waist.W else stored(n) for n in names})
    elif a[0] == "rests":
        for n in a[2:]:
            rests(n, a[1])
    elif a[0] == "unseen":
        unseen(*a[1:2])
    else:
        table(a[1])
