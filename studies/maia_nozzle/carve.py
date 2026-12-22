"""Carving tungsten out of the middle of the nozzle (`Nozzle.cavity`).

Behind the tip, the k4geo nozzle is a solid tungsten core around the bore,
a borated-polyethylene liner and 4 cm of tungsten cladding; the core holds
most of the 28.5 t. Here the core is hollowed between z0 = 1.5 m and
z1 = 5.6 m, keeping `wall_in` of tungsten around the bore (where the shower
develops) and the liner and cladding outside; the hollow is left empty or
filled with a cheap material (borated polyethylene, steel). All designs
use the optimised tip (e030) and run the full simulation (FTFP_BERT) on
the 1982 fresh decays, the same events as k4geo and e030 in final_r2.py.

The mesh also scores charged-particle and neutron fluence, which gives the
hit rate a silicon layer placed in the cavity would see per bunch crossing.

    python3 carve.py run
    python3 carve.py table      # results/carve.json + figures carve_*
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import hp_check  # noqa: E402
import nozzle as nzm  # noqa: E402
import occupancy as occ  # noqa: E402
import shape  # noqa: E402
import standard_figs as sf  # noqa: E402
from tufte_helpers import save_pdf  # noqa: E402

WORK = HERE / "work"
SRC = WORK / "source2"
RUNS = WORK / "runs_final"           # shared with final_r2.py (k4geo, e030)
Z0, Z1 = 150.0, 560.0
RHO = {"Tungsten_Alloy": 18.0, "BCH2": 0.93, "Steel": 7.87, "Vacuum": 0.0}


def cav(wall_in, fill, wall_out=0.0):
    return {"z0": Z0, "z1": Z1, "wall_in": wall_in, "wall_out": wall_out, "fill": fill}


VARIANTS = {   # name: (label, cavity)
    "hollow5_vac": ("hollow, 5 cm wall, empty", cav(5.0, "Vacuum")),
    "hollow2_vac": ("hollow, 2 cm wall, empty", cav(2.0, "Vacuum")),   # reaches VBF muon etas
    "hollow5_bch2": ("hollow, 5 cm wall, BCH2", cav(5.0, "BCH2")),
    "hollow5_steel": ("hollow, 5 cm wall, steel", cav(5.0, "Steel")),
    "hollow10_vac": ("hollow, 10 cm wall, empty", cav(10.0, "Vacuum")),
}


def designs():
    d = {"k4geo": shape.TipNozzle(shape.Tip(), "k4geo"),
         "e030": shape.TipNozzle(hp_check.e030(), "optimised tip e030, 10 deg")}
    for k, (lab, c) in VARIANTS.items():
        d[k] = shape.TipNozzle(hp_check.e030(), f"e030, {lab}", back=nzm.Nozzle(cavity=c))
    return d


def masses(nz):
    """Tonnes per nozzle: tungsten, and the filler."""
    back = nz.back or nzm.Nozzle()
    w = nz.tungsten_volume_l() * RHO["Tungsten_Alloy"] / 1e3
    fill = 0.0
    pcs = back.polycones()
    if "NozzleFill" in pcs:
        mat, planes = pcs["NozzleFill"]
        v = 0.0
        for (z0, a0, b0), (z1, a1, b1) in zip(planes, planes[1:]):
            h = z1 - z0
            cone = lambda r0, r1: np.pi * h / 3 * (r0 * r0 + r0 * r1 + r1 * r1)
            v += cone(b0, b1) - cone(a0, a1)
        fill = v / 1e3 * RHO[mat] / 1e3
    return w, fill


def chunks():
    return ev.split_source(SRC / "source.hepmc", 4, WORK / "chunks_s2")


def run():
    ch, _, _ = chunks()
    for name, nz in designs().items():
        print(name, flush=True)
        ev.evaluate(nz.validate(), ch, RUNS / name)


def cavity_fluence(res, nz, n_decays, kind):
    """Mean fluence [/cm2 per decay] in the cavity's cells, and at its inner
    and outer surfaces (first and last radial bin)."""
    a = res[f"fluence_{kind}_rz"] / n_decays
    rmax, halfz = res["edep_rz_extent"]
    r = np.linspace(0, rmax, a.shape[0] + 1)
    z = np.linspace(-halfz, halfz, a.shape[1] + 1)
    rc, zc = 0.5 * (r[1:] + r[:-1]), 0.5 * (z[1:] + z[:-1])
    back = nz.back
    out = {}
    for side, sgn in (("upstream", -1), ("downstream", +1)):
        cells, inner, outer = [], [], []
        for j, zz in enumerate(zc):
            az = sgn * zz
            if not Z0 + 2 < az < Z1 - 2:
                continue
            lo = back.r_bore(az) + back.cavity["wall_in"]
            hi = back.core_out(az) - back.cavity["wall_out"]
            ii = np.where((rc > lo) & (rc < hi))[0]
            if len(ii):
                cells.append(a[ii, j].mean())
                inner.append(a[ii[0], j])
                outer.append(a[ii[-1], j])
        out[side] = {"mean": float(np.mean(cells)), "inner_wall": float(np.mean(inner)),
                     "outer_wall": float(np.mean(outer))}
    return out


def fluence_map(res, n_decays, per_bx, label, tag):
    """Charged-particle fluence per bunch crossing (r-z), with the outline."""
    a = res["fluence_charged_rz"] / n_decays * per_bx
    rmax, halfz = res["edep_rz_extent"]
    r = np.linspace(0, rmax, a.shape[0] + 1)
    z = np.linspace(-halfz, halfz, a.shape[1] + 1)
    norm = LogNorm(vmin=max(a.max() * 1e-9, 1e-3), vmax=a.max())
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    gd = sorted((RUNS / tag / "c0").glob("*.gdml"))[0]
    sf._map(ax, a, r, z, norm, "magma_r", sf.outline(gd), (-6.2, 6.2), 60)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="magma_r"), cax=sf._key(ax))
    cb.outline.set_visible(False)
    cb.ax.tick_params(width=0.4, length=2, labelsize=7)
    cb.set_label(r"charged particles per cm$^2$ per bunch crossing", fontsize=7.5)
    ax.set_title(label, fontsize=8.5, loc="left")
    p = save_pdf(fig, sf.OUT / f"carve_fluence_{tag}")
    plt.close(fig)
    return p


def table():
    meta = json.loads((SRC / "source.json").read_text())
    _, e_in, _ = chunks()
    n = len(e_in)
    n_dec = n * meta["n_decays"] / meta["n_events"]
    per_bx = meta["decays_per_bunch"]
    tbx = occ.bunch_times(SRC / "source.hepmc")
    ds = designs()
    res = {k: dict(np.load(RUNS / k / "result.npz", allow_pickle=True))
           for k in ds if (RUNS / k / "result.npz").exists()}
    ref, base = res["k4geo"], res["e030"]
    oref, obase = occ.per_event(ref, tbx, n), occ.per_event(base, tbx, n)
    out = {}
    for k, r in res.items():
        w, fill = masses(ds[k])
        o = occ.per_event(r, tbx, n)
        row = {"W_t": w, "fill_t": fill,
               "vs_k4geo": {**{q: ev.paired_ratio(ref, r, n, q)
                               for q in ("N", "N_gamma", "N_neutron", "E")},
                            **occ.compare(oref, o)},
               "vs_e030": {**{q: ev.paired_ratio(base, r, n, q)
                              for q in ("N", "N_gamma", "N_neutron", "E")},
                           **occ.compare(obase, o)}}
        if k in VARIANTS:
            row["cavity_per_bx"] = {kind: {s: {q: v * per_bx for q, v in d.items()}
                                           for s, d in cavity_fluence(r, ds[k], n_dec, kind).items()}
                                    for kind in ("charged", "neutron")}
        out[k] = row
        v = row["vs_e030"]
        print(f"{k:14s} W {w:5.1f} t + fill {fill:4.1f} t | vs e030: tracker "
              f"{v['trk_total'][0]:.2f}+-{v['trk_total'][1]:.2f} ECAL {v['ecal_n'][0]:.2f}"
              f"+-{v['ecal_n'][1]:.2f} all {v['N'][0]:.2f} neutrons {v['N_neutron'][0]:.2f} "
              f"energy {v['E'][0]:.2f}", flush=True)
        if "cavity_per_bx" in row:
            c = row["cavity_per_bx"]["charged"]
            print(f"{'':14s} cavity charged /cm2/BX: upstream {c['upstream']['mean']:.3g} "
                  f"(inner {c['upstream']['inner_wall']:.3g}, outer {c['upstream']['outer_wall']:.3g}), "
                  f"downstream {c['downstream']['mean']:.3g}", flush=True)
    (HERE / "results" / "carve.json").write_text(json.dumps(out, indent=1, default=float))
    labels = {"k4geo": "k4geo", "e030": "e030", **{k: v[0] for k, v in VARIANTS.items()}}
    for p in sf.make([(labels[k], RUNS / k) for k in res], n_dec, "carve"):
        print(p)
    for k in VARIANTS:
        if k in res and "fluence_charged_rz" in res[k]:
            print(fluence_map(res[k], n_dec, per_bx, labels[k], k))
    return out


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
