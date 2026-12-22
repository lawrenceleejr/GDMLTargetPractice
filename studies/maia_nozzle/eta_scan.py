"""How far forward can the detector see? The nozzle's outer cone vs occupancy.

The nozzle hides everything inside its outer cone: 10 deg, |eta| > 2.44. A
narrower cone opens the detector further forward but takes away tungsten just
where the shower photons leave. This prices it: the optimised bore (e030)
inside projective cones, r_out = z tan(theta) up to 1 m, then the k4geo line
to 55 cm at 5.95 m, at |eta| = 2.6, 2.8 and 3.0, scored for tracker and ECAL
occupancy on the same fresh decays as final_r2.py. Every bore respects the
5-sigma beam stay-clear (nzm.Nozzle.validate).

The ECAL endcap of MAIA_v0 starts at r = 31 cm, z = 2.31 m, |eta| = 2.70:
beyond that the detector itself would have to grow, not just the nozzle.

    python3 eta_scan.py geometry   # acceptances, tungsten; seconds
    python3 eta_scan.py run
    python3 eta_scan.py table      # results/eta_scan.json + figures eta_*
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import hp_check  # noqa: E402
import nozzle as nzm  # noqa: E402
import occupancy as occ  # noqa: E402

WORK = HERE / "work"
RUNS = WORK / "runs_final"
SRC = WORK / "source2"
ETAS = (2.6, 2.8, 3.0)
WALL = 0.3          # cm of tungsten at least between bore and outer surface
GREY, INK, BLUE, RED = "#9a9a9a", "#1f1f1f", "#4c72b0", "#c44e52"


def eta(theta_deg):
    return -math.log(math.tan(math.radians(theta_deg) / 2))


def theta(e):
    return math.degrees(2 * math.atan(math.exp(-e)))


def nozzle(e, tip=None, label=None, **kw):
    """`tip`'s bore in a projective cone reaching |eta| = e; the bore gives
    way where it would leave less than WALL of tungsten."""
    tip = tip or hp_check.e030()
    a = theta(e)
    out = lambda z: math.tan(math.radians(a)) * z
    pts = [(z, min(r, out(z) - (WALL if z > tip.z_tip else 0.0))) for z, r in tip.bore()]
    pts = [p for p in pts if p[0] <= 100.0]
    bore = pts + [(100.1, nzm.stay_clear(100.1)), (595.0, 1.78)]
    return nzm.Nozzle(angle_deg=a, z_tip=tip.z_tip, r_tip=out(tip.z_tip), bore=bore,
                      label=label or f"e030 bore, cone to eta {e:g}", **kw)


def designs():
    return {f"eta{e:g}": nozzle(e) for e in ETAS}


def tagger_reach(wall_in, planes, z_kw=None, need=3):
    """|eta| range in which a straight line from the IP crosses >= need of the
    tagger planes in a cavity with wall_in cm of tungsten around the bore."""
    nz = nzm.Nozzle(cavity={"z0": 150.0, "z1": 560.0, "wall_in": wall_in, "wall_out": 0.0,
                            "fill": "Vacuum"}, tag_planes=planes, **(z_kw or {})).validate()
    th = np.radians(np.linspace(0.1, 12, 24000))
    n = sum(((np.tan(th) * z >= nz.r_bore(z) + wall_in) & (np.tan(th) * z <= nz.core_out(z)))
            .astype(int) for z in planes)
    ok = np.degrees(th[n >= need])
    return eta(ok.max()), eta(ok.min())


def geometry():
    import tagger
    out = {"nozzles": {}, "tagger": {}}
    k4 = nzm.Nozzle()
    for name, nz in {"k4geo": k4, **designs()}.items():
        nz.validate()
        h = nz.acceptance_deg()
        out["nozzles"][name] = {"hidden_deg": h, "eta": eta(h),
                                "tungsten_t": nz.tungsten_volume_l() * 18.0 / 1000}
    out["ecal_endcap_eta"] = eta(math.degrees(math.atan2(occ.ECAL_E["rmin"], occ.ECAL_E["zmin"])))
    for w in (5.0, 3.0, 2.0):
        out["tagger"][f"wall {w:g} cm"] = tagger_reach(w, tagger.PLANES)
    print(json.dumps(out, indent=1))
    return out


def chunks():
    return ev.split_source(SRC / "source.hepmc", 4, WORK / "chunks_s2")


def run():
    ch, _, _ = chunks()
    for name, nz in designs().items():
        print(name, flush=True)
        ev.evaluate(nz.validate(), ch, RUNS / name)


def table():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import standard_figs
    from tufte_helpers import save_pdf, spines_to_data_range
    plt.style.use(str(HERE / "tufte.mplstyle"))
    meta = json.loads((SRC / "source.json").read_text())
    _, e_in, _ = chunks()
    n = len(e_in)
    n_dec = n * meta["n_decays"] / meta["n_events"]
    tbx = occ.bunch_times(SRC / "source.hepmc")
    geo = geometry()
    labels = {"k4geo": "k4geo", "e030": "e030", **{f"eta{e:g}": f"e030, eta {e:g}" for e in ETAS}}
    keys = [k for k in labels if (RUNS / k / "result.npz").exists()]
    res = {k: dict(np.load(RUNS / k / "result.npz", allow_pickle=True)) for k in keys}
    oref = occ.per_event(res["k4geo"], tbx, n)
    out = {"geometry": geo, "designs": {}}
    for k in keys:
        g = geo["nozzles"]["k4geo" if k == "e030" else k]
        row = {q: ev.paired_ratio(res["k4geo"], res[k], n, q)
               for q in ("N", "N_gamma", "N_neutron", "E")}
        row["occupancy"] = occ.compare(oref, occ.per_event(res[k], tbx, n))
        row["eta"] = g["eta"]
        out["designs"][k] = row
        o = row["occupancy"]
        print(f"{labels[k]:14s} eta {g['eta']:.2f}  tracker {o['trk_total'][0]:.2f}+-"
              f"{o['trk_total'][1]:.2f}  ECAL {o['ecal_n'][0]:.2f}+-{o['ecal_n'][1]:.2f}  "
              f"all {row['N'][0]:.2f}  neutrons {row['N_neutron'][0]:.2f}")
    (HERE / "results" / "eta_scan.json").write_text(json.dumps(out, indent=1, default=float))

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ks = [k for k in keys if k != "k4geo"]
    x = [out["designs"][k]["eta"] for k in ks]
    for q, c, lab in (("trk_total", INK, "tracker"), ("ecal_n", RED, "ECAL")):
        y = np.array([out["designs"][k]["occupancy"][q] for k in ks])
        ax.plot(x, y[:, 0], "o-", color=c, ms=3, lw=0.8)
        ax.vlines(x, y[:, 0] - y[:, 1], y[:, 0] + y[:, 1], color=c, lw=0.6)
        ax.annotate(lab, (x[-1], y[-1, 0]), xytext=(5, 0), textcoords="offset points",
                    color=c, fontsize=8, va="center")
    ax.axhline(1.0, color=GREY, lw=0.5)
    ax.annotate("k4geo today", (x[0], 1.0), xytext=(0, 3), textcoords="offset points",
                color=GREY, fontsize=7)
    ax.set_yscale("log")
    ax.set_xlabel(r"$|\eta|$ the detector can see past the nozzle")
    ax.set_ylabel("occupancy (ratio to k4geo)")
    spines_to_data_range(ax)
    print(save_pdf(fig, standard_figs.OUT / "eta_occupancy"))
    plt.close(fig)
    for p in standard_figs.make([(labels[k], RUNS / k) for k in keys], n_dec, "eta"):
        print(p)


if __name__ == "__main__":
    {"geometry": geometry, "run": run, "table": table}[sys.argv[1]]()
