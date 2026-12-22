"""Would tracker planes in the hollow nozzle be fully occupied?

Shower debris crossing the five tagger planes (tagger.py) in one bunch
crossing, turned into the fraction of silicon pixels hit: every charged
particle hits; a photon hits with its probability to interact in the sensor
and leave more than the threshold (occupancy.py). An inclined track lights
several pixels, 1 + t tan(theta) / pitch (at most MAX_CLUSTER). Then what is
left after asking for the arrival time of a muon from the IP, and a
direction pointing back to it. Per nozzle: the upstream side of the beam that
enters through it, plus the downstream side of the other beam.

    python3 tagger_debris.py quick          # a small sample now (5 cm wall)
    python3 tagger_debris.py table [quick]  # results/tagger_debris[_quick].json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import occupancy as occ  # noqa: E402
import tagger  # noqa: E402
from hepmc_io import read_events, write_events  # noqa: E402

SENSOR_T = 0.01                      # cm of active silicon (100 um)
CELLS = {"50 x 50 um pixels": (0.005, 0.005), "50 um x 1 mm macro-pixels": (0.005, 0.1),
         "50 um x 1 cm strips": (0.005, 1.0)}
MAX_CLUSTER = 20.0
WINDOWS = (0.1, 1.0)                 # ns around the muon's arrival
POINTING = 0.1                       # rad
QUICK = tagger.OUT / "debris_quick"
N_QUICK = 48                         # events per process, 2 processes


def quick_chunks():
    full, _, _ = ev.split_source(tagger.SRC / "source.hepmc", 4, tagger.WORK / "chunks_s2")
    QUICK.mkdir(parents=True, exist_ok=True)
    out = []
    for path, first, _ in full[:2]:
        p = QUICK / Path(path).name
        if not p.exists():
            evs = []
            for e in read_events(path):
                evs.append(e)
                if len(evs) == N_QUICK:
                    break
            write_events(p, evs)
        out.append((p, first, N_QUICK))
    return out


def quick():
    tagger._run(quick_chunks(), QUICK / "run", info=False, bias=1.0, mesh=False, wall=5.0,
                pdgs=tagger.DEBRIS_PDG)


def hit_weight(c):
    """(hits per crossing particle, tan of the incidence angle)."""
    p = np.sqrt(c["px"] ** 2 + c["py"] ** 2 + c["pz"] ** 2)
    cos = np.maximum(np.abs(c["pz"]) / np.maximum(p, 1e-30), 0.05)
    w = np.where(np.isin(np.abs(c["pdg"]), (11, 13, 211, 321, 2212)), 1.0, 0.0)
    g = c["pdg"] == 22
    e = np.maximum(c["ke"], 1e-3)
    conv = 1 - np.exp(-occ.mu_si(e) * occ.RHO_SI * SENSOR_T / cos)
    w = np.where(g, np.where(occ.max_deposit(e) > occ.SI_THR, conv, 0.0), w)
    return w, np.sqrt(1 - cos ** 2) / cos


def analyse(workdir, firsts, n_events, wall):
    meta = json.loads((tagger.SRC / "source.json").read_text())
    scale = meta["decays_per_bunch"] / (n_events * meta["n_decays"] / meta["n_events"])
    tbx = occ.bunch_times(tagger.SRC / "source.hepmc")
    c = tagger.crossings(workdir, firsts, pdgs=tagger.DEBRIS_PDG)
    dt = c["t"] - tbx[c["event"].astype(int)] - c["R"] / tagger.C_MM_NS
    w, tan = hit_weight(c)
    r = np.hypot(c["x"], c["y"]) / 10
    back = tagger.nozzle(wall).back
    g, n = c["pdg"] == 22, c["pdg"] == 2112
    out = {"wall_cm": wall, "events": n_events, "sensor_um": SENSOR_T * 1e4, "planes": []}
    for k, z in enumerate(tagger.PLANES):
        lo, hi = back.r_bore(z) + wall, back.core_out(z)
        for part, a, b in (("all", lo, hi), ("inner 2 cm", lo, lo + 2), ("outer 2 cm", hi - 2, hi)):
            area = np.pi * (b * b - a * a)
            here = (c["plane"] == k) & (r >= a) & (r < b)
            per = lambda m, x: float(x[m].sum() * scale / area)
            by_ev = np.bincount(c["event"][here].astype(int), w[here], len(tbx))
            tot = max(by_ev.sum(), 1e-30)
            row = {"plane": k, "z_cm": z, "part": part, "area_cm2": area,
                   "charged_cm2": per(here & ~g & ~n, w), "photons_cm2": per(here & g, np.ones_like(w)),
                   "photon_hits_cm2": per(here & g, w), "neutrons_cm2": per(here & n, np.ones_like(w)),
                   "hits_cm2": per(here, w), "rel_err": float(np.sqrt((by_ev ** 2).sum()) / tot),
                   "hits_cm2_from_other_beam": per(here & (c["side"] == "downstream"), w)}
            for t in WINDOWS:
                m = here & (np.abs(dt) < t)
                row[f"hits_cm2_{t:g}ns"] = per(m, w)
                row[f"hits_cm2_{t:g}ns_pointing"] = per(m & (c["alpha"] < POINTING), w)
            if w[here].sum() > 0:
                o = np.argsort(dt[here])
                cum = np.cumsum(w[here][o]) / w[here].sum()
                row["dt_ns_q05_50_95"] = [float(dt[here][o][min(np.searchsorted(cum, q), len(o) - 1)])
                                          for q in (0.05, 0.5, 0.95)]
            for name, (pitch, length) in CELLS.items():
                size = np.minimum(1 + SENSOR_T * tan / pitch, MAX_CLUSTER)
                for tag, m in (("", here), ("_0.1ns", here & (np.abs(dt) < 0.1))):
                    row[f"occupancy {name}{tag}"] = float(
                        1 - np.exp(-(w[m] * size[m]).sum() * scale / area * pitch * length))
            out["planes"].append(row)
    return out


def table(which=""):
    if which == "quick":
        ch = quick_chunks()
        res = {"wall5": analyse(QUICK / "run", [f for _, f, _ in ch], N_QUICK * len(ch), 5.0)}
    else:
        ch, e_in, _ = ev.split_source(tagger.SRC / "source.hepmc", 4, tagger.WORK / "chunks_s2")
        res = {f"wall{w:g}": analyse(tagger.out_dir(w) / "bib", [f for _, f, _ in ch], len(e_in), w)
               for w in tagger.WALLS if (tagger.out_dir(w) / "bib" / "c3" / "done").exists()}
    name = "tagger_debris" + ("_quick" if which else "")
    (HERE / "results" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    names = list(CELLS)
    for w, d in res.items():
        print(w, d["events"], "events; per BX per cm2")
        for r in d["planes"]:
            print(f"z {r['z_cm'] / 100:.1f} m {r['part']:10s} charged {r['charged_cm2']:7.0f} photons "
                  f"{r['photons_cm2']:8.0f} -> hits {r['hits_cm2']:7.0f} +-{100 * r['rel_err']:.0f}% "
                  f"(other beam {r['hits_cm2_from_other_beam']:.1f}) n {r['neutrons_cm2']:7.0f} | occ "
                  + " ".join(f"{100 * r['occupancy ' + c]:.2f}%" for c in names)
                  + f" | in 1 ns {r['hits_cm2_1ns']:.2f}, 0.1 ns {r['hits_cm2_0.1ns']:.2f}, +pointing "
                  f"{r['hits_cm2_0.1ns_pointing']:.2f} | dt {np.round(r.get('dt_ns_q05_50_95', []), 1)}")
    return res


def radial(run, z, edges, per_event_scale):
    """Charged tracks per cm2 per BX against radius at |z| (both beams), from
    the fluence map; in solid tungsten this is the rate a thin slot would see."""
    r = np.load(tagger.WORK / "runs_final" / run / "result.npz", allow_pickle=True)
    a = r["fluence_charged_rz"] * per_event_scale
    rmax, halfz = r["edep_rz_extent"]
    re, ze = np.linspace(0, rmax, a.shape[0] + 1), np.linspace(-halfz, halfz, a.shape[1] + 1)
    rc, zc = 0.5 * (re[1:] + re[:-1]), 0.5 * (ze[1:] + ze[:-1])
    out = []
    for lo, hi in zip(edges, edges[1:]):
        ii = (rc > lo) & (rc < hi)
        out.append(sum(np.average(a[ii][:, np.abs(zc - g * z) < 15].mean(1), weights=rc[ii])
                       for g in (-1, 1)))
    return np.array(out)


def slots(z=530.0):
    """Figure: the rate in an empty cavity against thin slots in solid tungsten."""
    import matplotlib.pyplot as plt
    from tufte_helpers import save_pdf, spines_to_data_range
    meta = json.loads((tagger.SRC / "source.json").read_text())
    _, e_in, _ = ev.split_source(tagger.SRC / "source.hepmc", 4, tagger.WORK / "chunks_s2")
    scale = meta["decays_per_bunch"] / (len(e_in) * meta["n_decays"] / meta["n_events"])
    edges = np.array([7.0, 9.0, 12.0, 15.0, 20.0, 25.0, 30.0, 38.0])
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for run, col, lab in (("hollow5_vac", tagger.RED, "empty cavity"),
                          ("e030", tagger.INK, "solid tungsten (thin slots)")):
        y = radial(run, z, edges, scale)
        ax.stairs(y, edges, color=col, lw=1.1, baseline=None)
        ax.annotate(lab, (edges[4] + 0.5, y[4]), xytext=(0, 5), textcoords="offset points",
                    color=col, fontsize=9.5)
        print(run, np.round(y, 1))
    ax.set_yscale("log")
    ax.set_ylim(1, 1e3)
    ax.set_xlim(5, 40)
    ax.set_xlabel(f"radius of the plane at z = {z / 100:.1f} m [cm]")
    ax.set_ylabel("charged tracks per cm$^2$\nper bunch crossing")
    ax.minorticks_off()
    spines_to_data_range(ax)
    print(save_pdf(fig, HERE / "figures" / "tagger_slots"))
    plt.close(fig)


if __name__ == "__main__":
    {"quick": quick, "table": lambda: table(*sys.argv[2:3]), "slots": slots}[sys.argv[1]]()
