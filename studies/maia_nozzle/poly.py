"""More polyethylene in a slim nozzle, against the neutrons that n6y lets out between 0.6 and 2 m.

p<angle>_<share>_<clad>_<start>: the bore of n<angle>y; from <start> cm on, <share> % of the wall outside
the pockets (radius 1.65 cm) is borated polyethylene under <clad> cm of tungsten. Behind 2.2 m, or from
p..._<join> cm on, the layers of n<angle>y take over. The runs record neutrons too and every arrival time up to 1 us, in work/pool_n/.

k4geo's BCH2 carries the atom ratios of BCH2 as mass fractions: 50 % hydrogen by mass, 3.5 times what real
polyethylene holds. A name ending in _r (any nozzle, k4geo too) has real polyethylene with 10 % boron
instead; one ending in _z also has zirconium hydride with 5 % boron carbide up to 2.2 m.

    python3 poly.py full k4geo_r                      # everything, no shortcuts: work/runs_ir_maps/<name>
    python3 poly.py compare p8p_25_1_62_r             # against k4geo_r: results/poly_full.json
    python3 poly.py list p6_40_1_62_r
    python3 poly.py export p8p_25_1_62_r              # best/8deg/
    POOL_N=800 python3 poly.py run std k4geo_r n6y_r p6_40_1_62_r
    POOL_N=800 python3 poly.py table std k4geo_r      # results/poly_std_k4geo_r.json
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

import hotspots as hs
import leak_totals as LT
import narrow
import nozzle as nzm
import pool as P
import search

hs.LINEAGE.update(lineage_pdg=[22, 11, -11, 2112], lineage_max_ns=round(hs.T_IP + 1000))
hs.PHYS["hp"]["kill_after_ns"] = round(hs.T_IP + 1000)          # neutrons arrive late
OUT, POCKET = P.r2.WORK / "pool_n", 1.65
RES = Path(__file__).resolve().parent / "results"


REAL = """<material name="BCH2" state="solid">
      <D unit="g/cm3" value="1.0"/>
      <fraction n="0.125355" ref="H_e"/>
      <fraction n="0.1" ref="B_e"/>
      <fraction n="0.774645" ref="C_e"/>
    </material>"""                                             # "polyethylene, borated", PNNL-15870
ZRH = """
    <material name="ZrH2_B" state="solid">
      <D unit="g/cm3" value="5.3"/>
      <fraction n="0.0205" ref="H_e"/>
      <fraction n="0.9295" ref="Zr_e"/>
      <fraction n="0.0391" ref="B_e"/>
      <fraction n="0.0109" ref="C_e"/>
    </material>"""
ZR = '    <element name="Zr_e" formula="Zr" Z="40"><atom unit="g/mole" value="91.224"/></element>\n'


class Swap:
    """Any nozzle with the polyethylene's definition replaced; z: zirconium hydride up to 2.2 m too."""
    def __init__(self, t, kind):
        self.t, self.kind = t, kind

    def check(self):
        self.t.check()
        return self

    def to_dict(self):
        return {**self.t.to_dict(), "shield": self.kind}

    def layers(self):
        return self.t.layers()

    def gdml(self):
        if self.kind == "z":
            self.t.split = True
        text = P.r2.gdml(self.t)
        text, k = re.subn(r'<material name="BCH2".*?</material>', lambda m: REAL + (ZRH if self.kind == "z" else ""), text, flags=re.S)
        assert k == 1
        if self.kind == "z":
            text, k = re.subn(r'(<volume name="MidShield_\w+"><materialref ref=")\w+', r"\1ZrH2_B", text)
            assert k == 2
            text = text.replace("    <material ", ZR + "    <material ", 1)
        return text


class Tip(narrow.Tip):
    split = False

    def __init__(self, points, angle, share, clad, start, join=220.0, label=""):
        super().__init__(points, angle, label, layered=True)
        self.share, self.clad, self.start, self.join = share, clad, start, join

    def to_dict(self):
        return {**super().to_dict(), "poly": [self.share, self.clad, self.start, self.join]}

    def layers(self):
        old, o, a = super().layers(), self.outer, self.start
        bore = lambda z: nzm._interp(self.points, z)
        t = lambda z: self.share / 100 * (o(z) - POCKET - self.clad)
        zs = sorted({a, 100.0, 200.0, *np.arange(np.ceil(a / 10) * 10, 200, 20)})
        new = [(z, o(z) - self.clad - t(z), o(z) - (self.clad or 0.01)) for z in zs]          # the polyethylene
        core = lambda z: float(np.interp(z, zs, [q[1] for q in new])) - 0.01
        tail = lambda k: [q for q in old[k] if q[0] >= self.join]
        z1 = sorted({q[0] for q in self.points if q[0] < a} | {self.points[0][0], a})
        z2 = sorted({q[0] for q in self.points if a < q[0] <= 200} | set(zs))
        out = {"TipW": [(z, bore(z), o(z)) for z in z1] + [(z, bore(z), core(z)) for z in z2],
               "BackW": [(200.0, narrow.K4.r_bore(200.0), core(200.0)), *tail("BackW")],
               **({"MidShield": [*new, tail("BackBCH")[0]], "BackBCH": tail("BackBCH")} if self.split else {"BackBCH": [*new, *tail("BackBCH")]})}
        if self.clad:
            out["BackWCladding"] = [(z, r + 0.005, o(z)) for z, _, r in new] + tail("BackWCladding")
        else:                                                                       # bare up to 2 m, then the old cladding
            out["BackWCladding"] = [(200.0, o(200.0) - 0.005, o(200.0)), *tail("BackWCladding")]
        return out


def tip(name):
    if name[-2:] in ("_r", "_z"):
        return Swap(tip(name[:-2]), name[-1])
    if name[0] != "p":
        return narrow.tip(name) if name != "k4geo" else P.stored(name)
    a, *q = name[1:].split("_")
    t = narrow.tip(f"n{a}" + ("" if "y" in a else "y"))                                       # p7a_...: bore variant a of narrow.VAR; p8sy25_...: with a tip face of 2.5 cm
    p = Tip(t.points, t.angle, *map(float, q), label=name)
    p.straight = t.straight
    return p


def table(phys, base="k4geo", *names, seen=0):
    """seen: leave out the first seen hard electrons and all the rest (needs runs with POOL_N=0)."""
    def cut(x):
        return {**x, "p": {k: v[seen:] for k, v in x["p"].items()}, "r": {k: 0 * v for k, v in x["r"].items()}} if seen else x
    def leak(n):
        return {k: {"p": v["p"][seen:], "r": 0 * v["r"]} if seen else v for k, v in LT.score((phys, n), OUT).items()}
    names = names or sorted(p.parent.name for p in (OUT / phys).glob("*/shape.json"))
    ref, L = cut(P.score(OUT / phys / base)), {n: leak(n) for n in dict.fromkeys((base, *names))}
    rng = np.random.default_rng(3)
    b = {s: rng.poisson(1.0, (300, len(L[base]["neq"][s]))).astype("f4") for s in "pr"}
    bt = lambda x: b["p"] @ x["p"] + b["r"] @ x["r"]
    out = {}
    for n in L:
        r = {k: list(v[1:3]) for k, v in P.ratio(cut(P.score(OUT / phys / n)), ref).items() if k in search.GOAL}
        r |= {k: [float(sum(v[s].sum() for s in "pr") / sum(L[base][k][s].sum() for s in "pr")), float((bt(v) / bt(L[base][k])).std())] for k, v in L[n].items()}
        out[n] = r
        short = {"trk_total": "trk", "ecal_n": "ecal", "ecal_n_intime": "in time"}
        print(f"{n:15s}" + "  ".join(f"{short.get(k, k).replace(', into the detector', '')} {v[0]:.2f}+-{v[1]:.2f}" for k, v in r.items()
                                     if k in short or k.endswith("detector")) + f"  (energy, all {r['energy'][0]:.2f})")
    (RES / f"poly_{'unseen_' if seen else ''}{phys}_{base}.json").write_text(json.dumps(out, indent=1))


class Whole:
    """For evaluate.evaluate: the whole nozzle, k4geo beyond 1 m included."""
    def __init__(self, name):
        self.t = tip(name).check() if name != "k4geo_r" else None

    def write(self, path):
        k = nzm.gdml(narrow.K4) if self.t is None else self.t.gdml()
        path.write_text(k if self.t else re.sub(r'<material name="BCH2".*?</material>', REAL, k, flags=re.S))

    def to_dict(self):
        return self.t.to_dict() if self.t else {"label": "k4geo_r"}


def full(name):
    import evaluate as ev
    import winner as W
    ev.evaluate(Whole(name), W.L.chunks()[0], W.RUNS / name)


def maps(*names):
    """Only the energy-deposition pass (160 decay events, the ones full() uses too): work/maps/<name>.npz."""
    from concurrent.futures import ThreadPoolExecutor
    import evaluate as ev
    import winner as W
    ch, run, todo, dirs = W.L.chunks()[0], ev._run, [], {}
    ev._run = lambda *a: todo.append(a)
    for n in names:
        t, tasks = Whole(n), []
        for k, (c, first, m) in enumerate(ch):
            d = W.RUNS / n / f"c{k}"
            d.mkdir(parents=True, exist_ok=True)
            t.write(d / "nozzle.gdml")
            tasks.append((d, first, m))
        dirs[n] = ev._mesh_pass(tasks, ch, "nozzle.gdml", 7, None, None, None, 1, ev.N_MESH)
    ev._run = run
    todo.sort(key=lambda a: "3102".index(a[0].parent.parent.name[1]))        # the longest pieces first
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda a: run(*a), todo))
    (W.L.WORK / "maps").mkdir(exist_ok=True)
    n_tot = sum(c[2] for c in ch)
    for n, runs in dirs.items():
        rz = sum(ev.read_mesh(r / ev.MESH["file"]) for r, _ in runs) * n_tot / sum(m for _, m in runs)
        np.savez_compressed(W.L.WORK / "maps" / f"{n}.npz", edep_rz=rz, edep_rz_extent=np.array([ev.MESH["rmax_cm"], ev.MESH["halfz_cm"]]))
        print(n, f"{rz.sum() / n_tot:.4g} MeV per event", flush=True)


def compare(*names, base="k4geo_r"):
    """Hits, neutrons, damage and energy per event from the full simulations, relative to k4geo_r."""
    import pandas as pd
    import winner as W
    n = sum(c[2] for c in W.L.chunks()[0])
    nd = W.L and __import__("standard_figs").n_decays_of(W.L.SRC, n)
    t = W.occ.bunch_times(W.L.SRC / "source.hepmc", n)
    S = {}
    for k in dict.fromkeys((base, *names)):
        r = dict(np.load(W.RUNS / k / "result.npz", allow_pickle=True))
        h = W.at_detector(r, t, n)
        a = 10.0 if k.startswith("k4geo") else tip(k).t.angle if isinstance(tip(k), Swap) else tip(k).angle
        q = pd.DataFrame({b: r["cx_" + a_] for a_, b in (("pdg", "pdg"), ("ke", "ke_MeV"), ("x", "x_mm"), ("y", "y_mm"), ("z", "z_mm"), ("px", "px"), ("py", "py"), ("pz", "pz"))}).assign(weight=1.0)
        e = r["cx_event"].astype(int)
        S[k] = {**{g: h[g] for g in search.GOAL}, **{c: np.bincount(e, v, minlength=n) for c, v in LT.columns(q, a).items()}}
    b = np.random.default_rng(3).poisson(1.0, (400, n)).astype("f4")
    f = RES / "poly_full.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for k, v in S.items():
        out[k] = {c: [float(x.sum() / nd), float(x.sum() / S[base][c].sum()), float(((b @ x) / (b @ S[base][c])).std())] for c, x in v.items()}
        print(f"{k:15s}" + "  ".join(f"{c.replace(', into the detector', '*')} {q[1]:.3f}+-{q[2]:.3f}" for c, q in out[k].items() if c in search.GOAL or c.endswith("detector")))
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    if a[0] == "list":
        for n in a[1:]:
            t = tip(n).check()
            assert not narrow.overlaps(t.gdml()), narrow.overlaps(t.gdml())
            print(n, {k: [tuple(round(float(x), 2) for x in q) for q in v if 60 < q[0] < 240] for k, v in t.layers().items() if k != "TipW"})
    elif a[0] == "export":                                         # best/<angle>deg: GDML and all digits
        t = tip(a[1]).check()
        d = Path(__file__).resolve().parent / "best" / f"{t.t.angle:g}deg"
        d.mkdir(parents=True, exist_ok=True)
        (d / "nozzle_opt.gdml").write_text(t.gdml())
        (d / "best.json").write_text(json.dumps({"shape": a[1], "angle_deg": t.t.angle, "eta": narrow.eta(t.t.angle), "meets_k4geo_at_cm": t.t.z_meet,
                                                 "bore_cm": t.t.points, "planes_z_rmin_rmax_cm": t.layers()}, indent=1, default=float))
    elif a[0] == "run":
        for n in a[2:]:
            P.run(a[1], {n: tip(n).check()}, out=OUT / a[1])
            for x in (OUT / a[1] / n).glob("*/run/lineage.csv"):                  # the ancestry is not used here
                x.unlink()
    elif a[0] == "unseen":                    # POOL_N=0 python3 poly.py unseen std k4geo_r n10uy_r p8p_25_1_62_r
        table(*a[1:], seen=1600)
    elif a[0] == "full":
        full(a[1])
    elif a[0] == "maps":
        maps(*a[1:])
    elif a[0] == "compare":
        compare(*a[1:])
    else:
        table(*a[1:])
