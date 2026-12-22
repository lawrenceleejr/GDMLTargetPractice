"""Muon-tagger silicon in the nozzle: how full is it after one bunch crossing?

Counts everything that ionises, not only charged tracks. Each layer is 100 um
of real silicon; g4sim writes the energy every track leaves in it (SensorWriter):
particles crossing it, electrons set free inside it by photons, and recoils from
neutrons. Tungsten within 1 mm of the silicon and the silicon itself are run with
a 10 um production cut, so soft electrons leaving the metal are there too. The
deposits are shared over pixels along each track, summed, and a pixel fires above
500 electrons (1.8 keV). Source: ir_source.py (the real upstream tungsten).

Designs, both with the optimised tip:
* slots:  five 1 cm slots through the solid core, 2 cm of tungsten left
          around the bore;
* cavity: the core hollowed from 1.5 to 5.6 m, 5 cm left around the bore.

    python3 layers.py muons            # check of the silicon with 100 GeV muons
    python3 layers.py run [slots|cavity|k4geo|e030 ...]
    python3 layers.py table            # results/layers.json + figures layers_*
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
plt.style.use(str(HERE / "tufte.mplstyle"))
import evaluate as ev  # noqa: E402
import hp_check  # noqa: E402
import nozzle as nzm  # noqa: E402
import shape  # noqa: E402
from hepmc_io import write_events  # noqa: E402
from tufte_helpers import save_pdf, spines_to_data_range  # noqa: E402

WORK = HERE / "work"
SRC = WORK / "source_ir"
RUNS = WORK / "runs_ir"
PLANES = (170.0, 260.0, 350.0, 440.0, 530.0)
CUT_UM = 10.0
THR_KEV = 1.8
CELLS = {"25 um pixels": (0.0025, 0.0025), "50 um pixels": (0.005, 0.005),
         "50 um x 1 mm": (0.005, 0.1), "50 um x 1 cm": (0.005, 1.0)}      # cm
R_BINS = np.array([3.0, 4.0, 5.0, 7.0, 9.0, 12.0, 16.0, 21.0, 28.0, 40.0])  # cm
WINDOWS = (0.1, 1.0, 5.0)              # ns around a muon's arrival from the IP
C_CM_NS = 29.9792458
INK, GREY, BLUE, RED = "#1f1f1f", "#777777", "#4c72b0", "#c44e52"
PHOTON = ("compt", "phot", "conv", "Rayl")
SOFT_LOSS = ("eIoni", "hIoni", "muIoni", "ionIoni", "eBrem", "msc")


def designs():
    slots = nzm.Nozzle(slots={"z": PLANES, "width": 1.0, "wall": 2.0})
    cav = nzm.Nozzle(cavity={"z0": 150.0, "z1": 560.0, "wall_in": 5.0, "wall_out": 0.0,
                             "fill": "Vacuum"}, tag_planes=PLANES, silicon=True)
    return {"slots": shape.TipNozzle(hp_check.e030(), "slots in solid tungsten", back=slots),
            "cavity": shape.TipNozzle(hp_check.e030(), "open cavity", back=cav),
            "k4geo": shape.TipNozzle(shape.Tip(), "k4geo"),
            "e030": shape.TipNozzle(hp_check.e030(), "optimised tip")}


def extra(nz):
    """Sensors and the finer cut, for designs that hold silicon."""
    pcs = shape._fixed_blocks(nz.back) if nz.back is not None else {}
    names = [f"{n}_{s}" for n in pcs for s in ("right", "left")]
    si = [n for n in names if n.startswith("BlockSi")]
    if not si:
        return {}
    skin = [n for n in names if n.startswith("BlockSkin")]
    return {"sensors": si, "sensor_file": "sensors.csv",
            "region_cuts": [{"volumes": si + skin, "cut_um": CUT_UM}]}


def inner_radius(nz, z):
    b = nz.back
    return b.r_bore(z) + (b.slots["wall"] if b.slots else b.cavity["wall_in"])


def chunks():
    return ev.split_source(SRC / "source.hepmc", 4, WORK / "chunks_ir")


def run(names, mesh=True):
    ch, _, _ = chunks()
    for name in names or ["slots", "cavity"]:
        nz = designs()[name].validate()
        print(name, flush=True)
        ev.evaluate(nz, ch, RUNS / name, extra=extra(nz), mesh=mesh)


# ------------------------------------------------------------- deposits -> pixels
COLS = ("event", "sensor", "track", "parent", "pdg", "creator", "entered", "x0", "y0", "z0",
        "x1", "y1", "z1", "t", "ke", "edep")


def read_sensors(path, first=0):
    import csv
    rows = []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        rows = list(r)
    if not rows:
        return None
    a = np.array(rows, dtype=object)
    d = {c: a[:, i] for i, c in enumerate(COLS)}
    for c in COLS:
        if c in ("sensor", "creator"):
            d[c] = d[c].astype(str)
        elif c in ("event", "track", "parent", "pdg", "entered"):
            d[c] = d[c].astype(int)
        else:
            d[c] = d[c].astype(float)
    d["event"] = d["event"] + first
    d["plane"] = np.array([int(s.split("_")[0].removeprefix("BlockSi")) for s in d["sensor"]])
    d["right"] = np.array([s.endswith("right") for s in d["sensor"]])
    d["kind"] = kinds(d)
    neutral = np.isin(d["pdg"], (22, 2112, -2112))     # deposits where it interacts, not on its way
    for c in "xyz":
        d[c + "0"] = np.where(neutral, d[c + "1"], d[c + "0"])
    return d


def kinds(d):
    """What made each deposit: 0 a charged particle crossing the layer, 1 a photon
    interacting in it, 2 a neutron. Knock-on electrons follow their parent."""
    k = np.full(len(d["event"]), -1)
    k[d["entered"] == 1] = 0
    born = d["entered"] == 0
    k[born & np.isin(d["creator"], PHOTON)] = 1
    k[born & ~np.isin(d["creator"], PHOTON + SOFT_LOSS)] = 2
    key = {}                    # the first pass of each track (one line per pass)
    for i, est in enumerate(zip(d["event"], d["sensor"], d["track"])):
        key.setdefault(est, i)
    for i in np.flatnonzero(k < 0):
        j, hops = i, 0
        while j is not None and k[j] < 0 and hops < 50:
            j, hops = key.get((d["event"][j], d["sensor"][j], d["parent"][j])), hops + 1
        k[i] = k[j] if j is not None and k[j] >= 0 else 1      # parent left no charge: a photon
    return k


def fired(d, cell, thr=THR_KEV):
    """Pixels above threshold: dict of arrays (event, plane, right, r [cm], t, kind)."""
    px, py = cell
    x0, y0, x1, y1 = (d[c] / 10 for c in ("x0", "y0", "x1", "y1"))
    n = np.maximum(np.ceil(4 * np.maximum(np.abs(x1 - x0) / px, np.abs(y1 - y0) / py)), 1).astype(int)
    n = np.minimum(n, 4000)
    i = np.repeat(np.arange(len(n)), n)
    frac = (np.concatenate([np.arange(m) for m in n]) + 0.5) / n[i]
    x, y = x0[i] + frac * (x1 - x0)[i], y0[i] + frac * (y1 - y0)[i]
    e = (d["edep"] / n)[i]
    ix, iy = np.floor(x / px).astype(np.int64), np.floor(y / py).astype(np.int64)
    ids = np.stack([d["event"][i], d["plane"][i], d["right"][i], ix, iy], axis=1)
    u, inv = np.unique(ids, axis=0, return_inverse=True)
    inv = inv.ravel()
    tot = np.bincount(inv, e)
    order = np.lexsort((-e, inv))
    lead = i[order[np.r_[True, np.diff(inv[order]) > 0]]]          # largest contributor
    on = tot > thr
    r = np.hypot((u[:, 3] + 0.5) * px, (u[:, 4] + 0.5) * py)
    return {"event": u[on, 0], "plane": u[on, 1], "right": u[on, 2].astype(bool), "r": r[on],
            "t": d["t"][lead][on], "kind": d["kind"][lead][on]}


def load(name):
    ch, _, _ = chunks()
    parts = [read_sensors(RUNS / name / f"c{k}" / "run" / "sensors.csv", first)
             for k, (_, first, _) in enumerate(ch)]
    parts = [p for p in parts if p is not None]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    check(d)
    return d


def check(d):
    """No charged pass may lose less than a minimum-ionising particle along its straight
    line: lines joining separate passes of a curling track once did."""
    path = 1e3 * np.sqrt(sum((d[c + "1"] - d[c + "0"]) ** 2 for c in "xyz"))      # um
    charged = ~np.isin(d["pdg"], (22, 2112, -2112))
    path = path[charged]
    low = np.mean(d["edep"][charged] / np.maximum(path, 1.0) < 0.1)
    n25, n50 = (len(fired(d, CELLS[c])["r"]) for c in ("25 um pixels", "50 um pixels"))
    print(f"check: {100 * low:.1f}% of {len(path)} charged passes below 0.1 keV/um; pixels fired "
          f"{n25} (25 um) {n50} (50 um)")
    assert low < 0.05 and n25 >= n50, "deposits smeared along false tracks"


def analyse(name, nz, d, meta):
    per_bx = meta["decays_per_bunch"] / meta["n_decays"]
    out = {"label": nz.label, "planes": []}
    pix = {c: fired(d, size) for c, size in CELLS.items()}
    for k, z in enumerate(PLANES):
        lo, hi = inner_radius(nz, z) + 0.05, nz.back.core_out(z) - 0.05
        edges = np.r_[lo, R_BINS[(R_BINS > lo + 0.3) & (R_BINS < hi - 0.3)], hi]
        for a, b in [(lo, hi), *zip(edges, edges[1:])]:
            area = np.pi * (b * b - a * a)
            row = {"plane": k, "z_cm": z, "r0": a, "r1": b, "whole": (a, b) == (lo, hi)}
            for c, (px, py) in CELLS.items():
                p = pix[c]
                here = (p["plane"] == k) & (p["r"] >= a) & (p["r"] < b)
                per_cell = per_bx * px * py / area
                by_ev = np.bincount(p["event"][here])
                n = here.sum()
                dt = p["t"] - meta["t_bunch_at_ip_ns"] - np.hypot(p["r"], z) / C_CM_NS
                row[c] = {"occupancy": float(1 - np.exp(-n * per_cell)), "raw": int(n),
                          "cells_cm2": float(n * per_bx / area),
                          "rel_err": float(np.sqrt((by_ev ** 2).sum()) / max(n, 1)),
                          "by_kind": [float(np.mean(p["kind"][here] == j)) if n else 0.0
                                      for j in range(3)],
                          **{f"occupancy_{w:g}ns": float(1 - np.exp(-(here & (np.abs(dt) < w)).sum()
                                                                    * per_cell)) for w in WINDOWS},
                          **{f"raw_{w:g}ns": int((here & (np.abs(dt) < w)).sum()) for w in WINDOWS},
                          "before": float(np.mean(dt[here] < -5)) if n else 0.0}
            out["planes"].append(row)
    return out


def table():
    meta = json.loads((SRC / "source.json").read_text())
    res = {}
    for name in ("slots", "cavity"):
        if (RUNS / name / "result.npz").exists():
            nz = designs()[name]
            res[name] = analyse(name, nz, load(name), meta)
    (HERE / "results" / "layers.json").write_text(json.dumps(res, indent=1))
    for name, d in res.items():
        print("===", d["label"])
        for r in d["planes"]:
            p = r["50 um pixels"]
            print(f"z {r['z_cm'] / 100:.1f} m r {r['r0']:4.1f}-{r['r1']:4.1f}"
                  f"{'*' if r['whole'] else ' '} " + " ".join(
                      f"{c}: {100 * r[c]['occupancy']:6.2f}%" for c in CELLS)
                  + f" +-{100 * p['rel_err']:.0f}% kinds {np.round(p['by_kind'], 2)} before "
                  f"{p['before']:.2f} in 1 ns {100 * p['occupancy_1ns']:.3f}% ({p['raw_1ns']})")
    if "slots" in res:
        figures(res)
        vbf(res)
    return res


# ----------------------------------------------------------------- figures
def eta(r, z):
    return -np.log(np.tan(np.arctan2(r, z) / 2))


def _steps(rows, key, field="occupancy"):
    """eta edges and values (inner radius = high eta) of one layer."""
    rows = sorted((r for r in rows if not r["whole"]), key=lambda r: -r["r0"])
    x = [eta(rows[0]["r1"], rows[0]["z_cm"])] + [eta(r["r0"], r["z_cm"]) for r in rows]
    return np.array(x), np.array([100 * r[key][field] for r in rows])


def _axes(ylab):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.set_yscale("log")
    ax.set_xlabel(r"pseudorapidity of a muon through that radius, $|\eta|$")
    ax.set_ylabel(ylab)
    return fig, ax


def _finish(fig, ax, name, lo=0.03, xlo=2.8):
    ax.set_ylim(lo, 130)
    ax.set_yticks([t for t in (0.01, 0.1, 1, 10, 100) if t >= lo])
    ax.set_yticklabels([f"{t:g}%" for t in (0.01, 0.1, 1, 10, 100) if t >= lo])
    ax.minorticks_off()
    ax.axhline(100, color=GREY, lw=0.4, ls=(0, (2, 2)))
    ax.set_xlim(xlo, 6.3)
    ax.set_xticks([3, 4, 5, 6])
    spines_to_data_range(ax)
    save_pdf(fig, HERE / "figures" / name)
    plt.close(fig)


def figures(res):
    """Occupancy of one bunch crossing against the muon's eta: by layer, by cell
    size (last layer), for all hits and those in time with the muon, slots
    against the open cavity."""
    s = res["slots"]["planes"]
    layer = lambda d, k: [r for r in d if r["plane"] == k]
    c50 = "50 um pixels"
    fig, ax = _axes("50 $\\mu$m pixels hit per crossing")
    for k, z in enumerate(PLANES):
        x, y = _steps(layer(s, k), c50)
        col = str(0.75 - 0.18 * k) if k < 4 else RED
        ax.stairs(y, x, baseline=None, color=col, lw=0.9)
        ax.annotate(f"{z / 100:.1f} m", (x[0], y[0]), xytext=(-3, 0), textcoords="offset points",
                    ha="right", va="center", color=col, fontsize=9)
    _finish(fig, ax, "layers_by_plane", 0.03)
    fig, ax = _axes("cells hit per crossing, layer at 5.3 m")
    for c, col in zip(CELLS, (BLUE, RED, GREY, INK)):
        x, y = _steps(layer(s, 4), c)
        ax.stairs(y, x, baseline=None, color=col, lw=0.9)
        ax.annotate(c.replace("um", "$\\mu$m"), (x[0], y[0]), xytext=(-3, 0), textcoords="offset points",
                    ha="right", va="center", color=col, fontsize=9)
    _finish(fig, ax, "layers_by_cell", 0.03, 2.2)
    fig, ax = _axes("50 $\\mu$m pixels hit, layer at 5.3 m")
    for name, col in (("slots", RED), ("cavity", BLUE)):
        if name in res:
            x, y = _steps(layer(res[name]["planes"], 4), c50)
            ax.stairs(y, x, baseline=None, color=col, lw=1.0)
            ax.annotate({"slots": "thin slots", "cavity": "open cavity"}[name], (x[0], y[0]),
                        xytext=(-3, 0), textcoords="offset points", ha="right", va="center",
                        color=col, fontsize=9)
    _finish(fig, ax, "layers_slots_vs_cavity", 0.03, 2.4)


def vbf(res):
    """Share of VBF muons that cross at least 3 layers where fewer than 10% (1%)
    of the pixels are hit, and the pixel occupancy the median tagged muon meets."""
    import vbf_muons
    f = vbf_muons.load()
    for name in res:
        for c in ("25 um pixels", "50 um pixels"):
            for proc, mu in f.items():
                e = mu["eta"]
                occ = np.full((len(PLANES), len(e)), np.nan)
                for k in range(len(PLANES)):
                    x, y = _steps([r for r in res[name]["planes"] if r["plane"] == k], c)
                    i = np.searchsorted(x, e) - 1
                    ok = (i >= 0) & (i < len(y))
                    occ[k, ok] = y[i[ok]]
                inside = np.isfinite(occ).sum(axis=0) >= 3
                n = lambda lim: np.mean((np.nan_to_num(occ, nan=1e9) < lim).sum(axis=0) >= 3)
                print(f"{name} {c} {proc}: 3+ layers {100 * inside.mean():.0f}%, with <10% hit "
                      f"{100 * n(10):.0f}%, <1% {100 * n(1):.0f}%; median occupancy met "
                      f"{np.nanmedian(occ[:, inside]):.0f}%")


# ------------------------------------------------------------------ timing
PIX = "50 um pixels"
X0_W = 0.38                             # cm, tungsten alloy


def muon_weight(nz, k, r):
    """For a pixel hit at r [cm] in layer k: the density of Higgs-fusion muons
    crossing there [1/cm2], normalised over the layer. Summing it over hits
    gives the hit density a muon meets."""
    import vbf_muons
    z = PLANES[k]
    lo, hi = inner_radius(nz, z) + 0.05, nz.back.core_out(z) - 0.05
    rm = z * np.tan(2 * np.arctan(np.exp(-vbf_muons.load()["h"]["eta"])))
    edges = np.r_[lo, R_BINS[(R_BINS > lo + 0.3) & (R_BINS < hi - 0.3)], hi]
    n = np.histogram(rm, edges)[0]
    dens = n / n.sum() / (np.pi * (edges[1:] ** 2 - edges[:-1] ** 2))
    i = np.clip(np.searchsorted(edges, r) - 1, 0, len(dens) - 1)
    return np.where((r >= lo) & (r < hi), dens[i], 0.0)


def road(p_gev, start_cm=None):
    """Pixels within 3 sigma of where the previous two layers (or, for start_cm
    of tungsten already crossed, the previous layer and the IP) point, 90 cm on."""
    theta = lambda cm: 13.6e-3 / p_gev * np.sqrt(cm / X0_W) * (1 + 0.038 * np.log(cm / X0_W))
    s = 90 * (np.sqrt(2 / 3) * theta(89.0) if start_cm is None
              else np.sqrt(theta(start_cm) ** 2 + theta(89.0) ** 2 / 3))
    return np.pi * (3 * s) ** 2 / 0.005 ** 2 + 1


def timing():
    meta = json.loads((SRC / "source.json").read_text())
    per_bx = meta["decays_per_bunch"] / meta["n_decays"]
    out = {}
    for name in ("slots", "cavity"):
        nz, d = designs()[name], load(name)
        p = fired(d, CELLS[PIX])
        z = np.array(PLANES)[p["plane"]]
        dt = p["t"] - meta["t_bunch_at_ip_ns"] - np.hypot(p["r"], z) / C_CM_NS
        edges = np.arange(-40.5, 51.5, 1.0)
        rows = []
        for k in range(len(PLANES)):
            m = p["plane"] == k
            w = muon_weight(nz, k, p["r"][m]) * per_bx * 0.005 ** 2
            t = dt[m]
            area = np.pi * ((nz.back.core_out(PLANES[k]) - 0.05) ** 2
                            - (inner_radius(nz, PLANES[k]) + 0.05) ** 2)
            h, raw = np.histogram(t, edges, weights=w)[0], np.histogram(t, edges)[0]
            near = (t > -5) & (t < 10)              # flat enough: averages the few late hits
            ev_ = p["event"][m][near]
            per_ev = np.bincount(ev_, weights=w[near]) if near.any() else np.zeros(1)
            rows.append({"z_cm": PLANES[k], "per_ns": (1 - np.exp(-h)).tolist(), "raw": raw.tolist(),
                         "hit_before": float(1 - np.exp(-w[t < -1].sum())),
                         "rate_near": float(w[near].sum() / 15), "raw_near": int(near.sum()),
                         "decays_near": int((per_ev > 0).sum()),
                         "rate_near_err": float(np.sqrt((per_ev ** 2).sum()) / 15),
                         "uniform_rate_near": float(near.sum() * per_bx / area * 0.005 ** 2 / 15),
                         "n_pixels": float(area / 0.005 ** 2)})
            r = rows[-1]
            roads = "" if name != "slots" else "; random hits in the road, +-1 ns / +-0.1 ns: " + ", ".join(
                f"{e} TeV {road(1e3 * e) * r['rate_near'] * 2:.2g} / "
                f"{road(1e3 * e) * r['rate_near'] * 0.2:.2g}" for e in (1, 5))
            print(f"{name} {PLANES[k] / 100} m: hit before muon {100 * r['hit_before']:.1f}%, near the muon "
                  f"{100 * r['rate_near']:.4f} +- {100 * r['rate_near_err']:.4f} %/ns ({r['raw_near']} pixels, "
                  f"{r['decays_near']} decays){roads}")
        for label, use in (("last three layers", rows[2:]), ("last four", rows[1:])) \
                if name == "slots" else ():
            for half in (1.0, 0.1):
                for e in (1, 5):
                    occ = [r["uniform_rate_near"] * 2 * half for r in use]
                    f = occ[0] * use[0]["n_pixels"] * road(1e3 * e, use[0]["z_cm"] - 100) * occ[1]
                    for o in occ[2:]:
                        f *= road(1e3 * e) * o
                    print(f"  {name}: accidental tracks per crossing, {label}, +-{half} ns, p > {e} TeV: {f:.2g}")
        out[name] = {"edges_ns": edges.tolist(), "layers": rows}
        fig, ax = plt.subplots(figsize=(5.6, 3.5))
        floor = 1e-3
        e2 = np.arange(-41.0, 53.0, 2.0)                       # 2 ns bins, one centred on the muon
        for k, col in ((0, "#aaaaaa"), (2, INK), (4, RED)):
            m = p["plane"] == k
            w = muon_weight(nz, k, p["r"][m]) * per_bx * 0.005 ** 2
            y = 100 * (1 - np.exp(-np.histogram(dt[m], e2, weights=w)[0]))
            ok = y > 0
            ax.hlines(y[ok], e2[:-1][ok], e2[1:][ok], color=col, lw=1.6)
            i = int(np.argmax(y))
            ax.annotate(f"{PLANES[k] / 100:.1f} m", (e2[i] + 1, y[i]), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=col, fontsize=9)
        ax.axvline(0, color=BLUE, lw=0.8)
        ax.annotate("muon arrives", (0, 30), xytext=(4, 0), textcoords="offset points", color=BLUE,
                    fontsize=9, va="center")
        ax.set_yscale("log")
        ax.set_ylim(floor, 300)
        ax.set_yticks([1e-3, 1e-2, 0.1, 1, 10, 100])
        ax.set_yticklabels(["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
        ax.minorticks_off()
        ax.set_xlim(-41, 51)
        ax.set_xticks([-40, -30, -20, -10, 0, 10, 20, 30, 40, 50])
        ax.set_xlabel("hit time minus the muon's arrival at the layer [ns]")
        ax.set_ylabel("50 $\\mu$m pixels hit per 2 ns,\nwhere VBF muons cross")
        spines_to_data_range(ax)
        save_pdf(fig, HERE / "figures" / f"layers_time_{name}")
        plt.close(fig)
    (HERE / "results" / "layers_time.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------- check
def muons(n=400):
    nz = designs()["slots"].validate()
    out = WORK / "layers_muons"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    m, p = 105.6583755, 1e5
    evs = []
    for phi, eta in zip(rng.uniform(0, 2 * np.pi, n), rng.uniform(3.8, 4.4, n)):
        th = 2 * np.arctan(np.exp(-eta))
        evs.append({"particles": [{"pdg": 13, "px": p * np.sin(th) * np.cos(phi),
                                   "py": p * np.sin(th) * np.sin(phi), "pz": p * np.cos(th),
                                   "e": float(np.hypot(p, m)), "m": m, "x": 0.0, "y": 0.0, "z": 0.0,
                                   "t": 0.0}]})
    write_events(out / "muons.hepmc", evs)
    nz.write(out / "nozzle.gdml")
    import yaml
    cfg = ev.stage2_config("nozzle.gdml", "muons.hepmc", n, 5, mesh=False, extra=extra(nz))
    (out / "stage2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    ev._run(out / "stage2.yaml", out / "run", out / "run.log")
    d = read_sensors(out / "run" / "sensors.csv")
    check(d)
    mu = (np.abs(d["pdg"]) == 13) & (d["entered"] == 1)
    e = d["edep"][mu]
    print(f"muon crossings per event {mu.sum() / n:.2f} (5 layers); deposit median {np.median(e):.1f} "
          f"keV, 5-95% {np.quantile(e, .05):.1f}-{np.quantile(e, .95):.1f} keV; arrival minus z/c at "
          f"the last layer {np.median((d['t'] - np.sqrt(d['x0']**2 + d['y0']**2 + d['z0']**2) / 299.792458)[mu]):.4f} ns")
    f = fired(d, CELLS["50 um pixels"])
    print("fired pixels per muon and layer:", round(len(f["r"]) / mu.sum(), 2),
          "| event-layers with a fired pixel:", len(np.unique(f["event"] * 10 + f["plane"])) / mu.sum())


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2:]), "sensors": lambda: run(sys.argv[2:], mesh=False), "table": table, "timing": timing, "muons": muons}[sys.argv[1]]()
