"""Forward muon tagging inside the nozzle.

The tungsten in front of a hollow core (carve.py: e030 tip, core hollowed
from 1.5 to 5.6 m with a 5 or 2 cm wall around the bore) is 270-385 radiation
lengths and 10-14 nuclear interaction lengths deep along any line from the
IP: it stops every hadron and electron, but not a muon above a few GeV. That
makes the cavity a place for a forward muon tagger (polar angles ~1-5 deg,
eta ~3-5.4), for the forward muons of ZZ fusion and multiboson production
(vbf_muons.py: median |eta| 4.7). The wall sets the reach: 5 cm stops at
eta 4.75, 2 cm at 5.44, at the price of less shielding. Five 1 mm planes fill
the cavity's cross-section at z = 1.7 ... 5.3 m (nozzle.Nozzle.tag_planes).

* signal: single muons from the IP, uniform in eta 2.5-7, energy
  log-uniform 10 GeV - 5 TeV, through the nozzle; every plane records its
  muon crossings (the planes record and pass tracks).
* background: the 1982 fresh decays (work/source2) through the same nozzle,
  with Bethe-Heitler (gamma -> mu mu) and annihilation (e+ e- -> mu mu) muon
  pairs on and their cross sections x BIAS; muons are weighted back by their
  creator process (exit info). Muons from pion and kaon decays are unbiased.
* handles: pointing (the angle between the muon's momentum and the line
  from the IP to its hit) and prompt timing.
* the charged-particle hit density on each plane from the shower debris
  comes from the fluence map of the same cavity (carve.py hollow5_vac).

    python3 tagger.py run       # signal + background
    python3 tagger.py table     # results/tagger.json + figures tagger_*
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
plt.style.use(str(HERE / "tufte.mplstyle"))
import evaluate as ev  # noqa: E402
import hp_check  # noqa: E402
import nozzle as nzm  # noqa: E402
import occupancy as occ  # noqa: E402
import shape  # noqa: E402
from hepmc_io import read_events, write_events  # noqa: E402
from tufte_helpers import save_pdf, spines_to_data_range  # noqa: E402

WORK = HERE / "work"
SRC = WORK / "source2"
OUT = WORK / "tagger"
PLANES = (170.0, 260.0, 350.0, 440.0, 530.0)     # cm
CAVITY = {"z0": 150.0, "z1": 560.0, "wall_in": 5.0, "wall_out": 0.0, "fill": "Vacuum"}
WALLS = (5.0, 2.0)       # cm of tungsten around the bore
BIAS = 100.0
N_SIG = 6000
E_TAG = 5e5              # MeV: the detection threshold of arXiv:2411.00096
M_MU = 105.6583755
C_MM_NS = 299.792458
BH_CREATORS = ("GammaToMuPair", "AnnihiToMuPair", "ee2MuMu", "muPairProd")
INK, GREY, BLUE, RED = "#1f1f1f", "#9a9a9a", "#4c72b0", "#c44e52"


def nozzle(wall=5.0):
    back = nzm.Nozzle(cavity=dict(CAVITY, wall_in=wall), tag_planes=PLANES)
    return shape.TipNozzle(hp_check.e030(), "e030, hollow core with tagger planes", back=back)


VOLUMES = ["Detector"] + [f"BlockTag{k}_right" for k in range(len(PLANES))] \
          + [f"BlockTag{k}_left" for k in range(len(PLANES))]


def plane_of(status):
    """HepMC status -> (side, plane index): status 100 + i for VOLUMES[i]."""
    i = int(status) - 100
    n = len(PLANES)
    return ("downstream", i - 1) if i <= n else ("upstream", i - 1 - n)


# what the planes record in the background run: muons for the tag, and all the
# shower debris that would light up a silicon plane (tagger_debris.py)
DEBRIS_PDG = [11, -11, 13, -13, 22, 211, -211, 321, -321, 2212, 2112]


def extra(info=False, bias=1.0, pdgs=(13, -13)):
    pre = list(ev.MUON_PHYSICS)
    if bias != 1.0:
        pre += [f"/physics_lists/em/GammaToMuonsFactor {bias}",
                f"/physics_lists/em/PositronToMuonsFactor {bias}"]
    x = {"exit_volume": VOLUMES, "exit_kill_first_only": True, "exit_pdg_secondary": list(pdgs),
         "pre_init": pre}
    if info:
        x["exit_info"] = "leak_info.csv"
    return x


# ------------------------------------------------------------------ signal
def signal_source(path, n=None, seed=5):
    n = n or N_SIG
    rng = np.random.default_rng(seed)
    eta = rng.uniform(2.5, 7.0, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    ke = np.exp(rng.uniform(np.log(1e4), np.log(4.999e6), n))     # MeV
    q = rng.choice([13, -13], n)
    th = 2 * np.arctan(np.exp(-eta))
    p = np.sqrt(ke * (ke + 2 * M_MU))
    events = [{"particles": [{"pdg": int(q[i]), "px": p[i] * np.sin(th[i]) * np.cos(phi[i]),
                              "py": p[i] * np.sin(th[i]) * np.sin(phi[i]),
                              "pz": p[i] * np.cos(th[i]), "e": ke[i] + M_MU, "m": M_MU,
                              "x": 0.0, "y": 0.0, "z": 0.0, "t": 0.0}]} for i in range(n)]
    write_events(path, events)
    return {"eta": eta, "ke": ke}


def out_dir(wall):
    return OUT / f"wall{wall:g}"


def run_signal(wall, jobs=4):
    d = out_dir(wall) / "signal"
    d.mkdir(parents=True, exist_ok=True)
    truth = d / "truth.npz"
    if not truth.exists():
        t = signal_source(d / "muons.hepmc")
        np.savez(truth, **t)
    chunks, _, _ = _plain_chunks(d / "muons.hepmc", jobs, d / "chunks")
    _run(chunks, d / "run", info=False, bias=1.0, mesh=False, wall=wall)


def _plain_chunks(path, n_chunks, out_dir):
    """Split in order (the truth arrays follow the file order)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    events = list(read_events(path))
    parts = np.array_split(np.arange(len(events)), n_chunks)
    chunks = []
    for k, ii in enumerate(parts):
        p = out_dir / f"chunk{k}.hepmc"
        if not p.exists():
            write_events(p, [events[i] for i in ii])
        chunks.append((p, int(ii[0]), len(ii)))
    return chunks, None, None


def _run(chunks, workdir, info, bias, mesh, seed=7, wall=5.0, pdgs=(13, -13)):
    """One gdmltp run per chunk; the per-chunk directories keep leak.hepmc."""
    from concurrent.futures import ThreadPoolExecutor
    import os
    nz = nozzle(wall).validate()
    tasks = []
    for k, (chunk, first, n) in enumerate(chunks):
        c = Path(workdir).resolve() / f"c{k}"
        if (c / "run" / "leak.hepmc").exists() and (c / "done").exists():
            continue
        c.mkdir(parents=True, exist_ok=True)
        nz.write(c / "nozzle.gdml")
        if not (c / chunk.name).exists():
            os.link(chunk, c / chunk.name)
        cfg = ev.stage2_config("nozzle.gdml", chunk.name, n, seed + k, mesh=mesh,
                               extra=extra(info, bias, pdgs))
        (c / "stage2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        tasks.append(c)
    with ThreadPoolExecutor(len(tasks) or 1) as pool:
        list(pool.map(lambda c: ev._run(c / "stage2.yaml", c / "run", c / "run.log"), tasks))
    for c in tasks:
        (c / "done").write_text("")
        for f in (c / "run").glob("*.root"):
            f.unlink()


def run_background(wall):
    chunks, _, _ = ev.split_source(SRC / "source.hepmc", 4, WORK / "chunks_s2")
    _run(chunks, out_dir(wall) / "bib", info=True, bias=BIAS, mesh=False, wall=wall,
         pdgs=DEBRIS_PDG)


def run():
    for wall in WALLS:
        print(f"wall {wall:g} cm", flush=True)
        run_signal(wall)
        run_background(wall)


# ------------------------------------------------------------------ records
def crossings(workdir, chunk_firsts, pdgs=(13, -13)):
    """Plane crossings of `pdgs` (muons): dict of arrays (event, side, plane, x, y, z [mm],
    px, py, pz [MeV], t [ns], ke)."""
    cols = {k: [] for k in ("event", "status", "x", "y", "z", "px", "py", "pz", "t", "ke", "pdg")}
    statuses = tuple(range(101, 101 + 2 * len(PLANES)))
    for k, first in enumerate(chunk_firsts):
        f = Path(workdir) / f"c{k}" / "run" / "leak.hepmc"
        for e in read_events(f, statuses=statuses):
            for p in e["particles"]:
                if p["pdg"] not in pdgs:
                    continue
                cols["event"].append(first + e["number"])
                cols["status"].append(p["status"])
                for c in ("x", "y", "z", "px", "py", "pz", "t"):
                    cols[c].append(p[c])
                cols["ke"].append(p["e"] - p["m"])
                cols["pdg"].append(p["pdg"])
    out = {k: np.array(v) for k, v in cols.items()}
    sp = [plane_of(s) for s in out["status"]]
    out["side"] = np.array([s for s, _ in sp])
    out["plane"] = np.array([k for _, k in sp], dtype=int)
    r = np.sqrt(out["x"] ** 2 + out["y"] ** 2 + out["z"] ** 2)
    p = np.sqrt(out["px"] ** 2 + out["py"] ** 2 + out["pz"] ** 2)
    cosang = (out["x"] * out["px"] + out["y"] * out["py"] + out["z"] * out["pz"]) / (r * p)
    out["alpha"] = np.arccos(np.clip(cosang, -1, 1))            # pointing angle [rad]
    out["R"] = r
    return out


def table():
    out = {}
    for w in WALLS:
        if all((out_dir(w) / "bib" / f"c{k}" / "done").exists() for k in range(4)):
            print(f"=== {w:g} cm of tungsten around the bore")
            out[f"wall{w:g}"] = _table(w)
    (HERE / "results" / "tagger.json").write_text(json.dumps(out, indent=1, default=float))
    import tagger_debris
    tagger_debris.table()                 # silicon occupancy from the same runs
    return out


def _table(wall):
    meta = json.loads((SRC / "source.json").read_text())
    chunks_bib, e_in, _ = ev.split_source(SRC / "source.hepmc", 4, WORK / "chunks_s2")
    n_bib = len(e_in)
    n_dec = n_bib * meta["n_decays"] / meta["n_events"]
    per_bx = meta["decays_per_bunch"]
    tbx = occ.bunch_times(SRC / "source.hepmc")

    # --- signal
    d = out_dir(wall)
    truth = np.load(d / "signal" / "truth.npz")
    sig_firsts = [int(i[0]) for i in np.array_split(np.arange(N_SIG), 4)]
    sig = crossings(d / "signal" / "run", sig_firsts)
    sig_ok = (sig["side"] == "downstream") & (np.abs(sig["pdg"]) == 13)
    # --- background
    firsts = [first for _, first, _ in chunks_bib]
    bib = crossings(d / "bib", firsts)
    creators = _creators(d / "bib", firsts)
    w = np.array([1.0 / BIAS if creators.get(_key(bib, i), "") in BH_CREATORS else 1.0
                  for i in range(len(bib["event"]))])
    bib["w"] = w
    bib["dt"] = bib["t"] - tbx[bib["event"].astype(int)] - bib["R"] / C_MM_NS
    sig["dt"] = sig["t"] - sig["R"] / C_MM_NS
    scale = per_bx / n_dec                       # weighted muons per decay -> per BX

    out = {"wall_cm": wall, "planes_cm": PLANES, "bias": BIAS, "per_bx_decays": per_bx,
           "creators": {c: int(sum(1 for v in creators.values() if v == c))
                        for c in set(creators.values())}}
    # signal acceptance by eta: planes crossed (downstream)
    n_planes = np.zeros(N_SIG, int)
    for evn in np.unique(sig["event"][sig_ok]):
        n_planes[int(evn)] = len(np.unique(sig["plane"][sig_ok & (sig["event"] == evn)]))
    out["signal"] = {"eta": truth["eta"].tolist(), "ke": truth["ke"].tolist(),
                     "n_planes": n_planes.tolist()}
    # pointing: per crossing, for signal above 50 GeV and for background
    a_sig = sig["alpha"][sig_ok & (sig["ke"] > 5e4)]
    cuts = np.logspace(-4, -0.5, 36)
    rows = []
    for side in ("downstream", "upstream"):
        m = bib["side"] == side
        for k in range(len(PLANES)):
            mk = m & (bib["plane"] == k)
            rows.append({"side": side, "plane": k, "z_cm": PLANES[k],
                         "muons_per_bx": float(bib["w"][mk].sum() * scale),
                         "raw": int(mk.sum()),
                         "above_500GeV_per_bx": float(bib["w"][mk & (bib["ke"] > E_TAG)].sum() * scale),
                         "pointing_per_bx": {f"{c:.4g}": float(bib["w"][mk & (bib["alpha"] < c)
                                                                       & (np.abs(bib["dt"]) < 1)].sum()
                                                            * scale) for c in cuts}})
    out["background"] = rows
    out["signal_pointing_eff"] = {f"{c:.4g}": float((a_sig < c).mean()) for c in cuts}
    out["signal_alpha_quantiles"] = {q: float(np.quantile(a_sig, q)) for q in (0.5, 0.9, 0.95, 0.99)}
    # debris: charged hits per cm2 per BX on each plane from the hollow core's fluence map
    out["debris"] = _debris(n_dec, per_bx, wall)
    out["vbf"] = _vbf(truth, n_planes)
    _report(out)
    figs(out, sig, sig_ok, bib)
    return out


def _key(rec, i):
    return (int(rec["event"][i]), int(rec["status"][i]), int(rec["pdg"][i]),
            round(float(rec["x"][i])), round(float(rec["y"][i])))


def _creators(workdir, firsts):
    """(global event, status, pdg, x, y [mm, rounded]) -> creator process,
    from leak_info.csv (the exit record and the HepMC file agree to < 1 mm)."""
    import csv
    out = {}
    for k, first in enumerate(firsts):
        f = Path(workdir) / f"c{k}" / "run" / "leak_info.csv"
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if int(row["status"]) < 101 or abs(int(row["pdg"])) != 13:
                    continue
                out[(first + int(row["event"]), int(row["status"]), int(row["pdg"]),
                     round(float(row["x_mm"])), round(float(row["y_mm"])))] = row["creator"]
    return out


def _vbf(truth, n_planes):
    """Fraction of the VBF / multiboson muons (vbf_muons.py) that cross >= 3
    planes: the simulated efficiency above 500 GeV, in bins of eta, folded
    with each process's eta spectrum (muons below 500 GeV count as lost)."""
    if not (HERE / "results" / "vbf_muons.npz").exists():
        return None
    import vbf_muons
    edges = np.linspace(2.5, 7.0, 46)
    hard = truth["ke"] > E_TAG
    den, _ = np.histogram(truth["eta"][hard], edges)
    num, _ = np.histogram(truth["eta"][hard & (n_planes >= 3)], edges)
    eff = num / np.maximum(den, 1)
    out = {}
    for p, s in vbf_muons.load().items():
        h, _ = np.histogram(s["eta"][s["e"] * 1e3 > E_TAG], edges)
        out[p] = float((h * eff).sum() / len(s["eta"]))
    return out


def _debris(n_dec, per_bx, wall):
    """Charged and neutron fluence per BX on each plane's area (cavity cells
    at the plane's z), from carve.py's hollow5_vac run."""
    f = WORK / "runs_final" / f"hollow{wall:g}_vac" / "result.npz"
    if not f.exists():
        return None
    res = dict(np.load(f, allow_pickle=True))
    rmax, halfz = res["edep_rz_extent"]
    out = {}
    for kind in ("charged", "neutron"):
        a = res[f"fluence_{kind}_rz"] / n_dec * per_bx
        r = np.linspace(0, rmax, a.shape[0] + 1)
        z = np.linspace(-halfz, halfz, a.shape[1] + 1)
        rc, zc = 0.5 * (r[1:] + r[:-1]), 0.5 * (z[1:] + z[:-1])
        back = nozzle(wall).back
        rows = []
        for side, sgn in (("downstream", 1), ("upstream", -1)):
            for k, zp in enumerate(PLANES):
                j = int(np.argmin(np.abs(zc - sgn * zp)))
                lo = back.r_bore(zp) + wall
                hi = back.core_out(zp)
                ii = (rc > lo) & (rc < hi)
                area = np.pi * (hi ** 2 - lo ** 2)
                rows.append({"side": side, "plane": k, "per_cm2_per_bx": float(a[ii, j].mean()),
                             "inner_per_cm2": float(a[ii, j][0]), "outer_per_cm2": float(a[ii, j][-1]),
                             "per_plane_per_bx": float((a[ii, j] * np.pi
                                                        * np.diff(r ** 2)[ii]).sum()),
                             "area_cm2": float(area)})
        out[kind] = rows
    return out


def _report(out):
    print("fraction of VBF muons tagged (>= 3 planes):", out["vbf"])
    print("creators of background plane crossings:", out["creators"])
    print("signal pointing angle quantiles (E > 50 GeV):",
          {k: f"{v * 1e3:.2f} mrad" for k, v in out["signal_alpha_quantiles"].items()})
    print(f"{'side':10s} {'plane':>5s} {'z [m]':>6s} {'muons/BX':>10s} {'raw':>6s} {'>500 GeV':>10s}")
    for r in out["background"]:
        print(f"{r['side']:10s} {r['plane']:5d} {r['z_cm'] / 100:6.2f} {r['muons_per_bx']:10.3g} "
              f"{r['raw']:6d} {r['above_500GeV_per_bx']:10.3g}")
    if out["debris"]:
        for r in out["debris"]["charged"]:
            print(f"debris {r['side']:10s} plane {r['plane']}: {r['per_cm2_per_bx']:.3g} charged/cm2/BX "
                  f"(inner {r['inner_per_cm2']:.3g}, outer {r['outer_per_cm2']:.3g}), "
                  f"{r['per_plane_per_bx']:.3g} per plane per BX")


# ------------------------------------------------------------------ figures
def figs(out, sig, sig_ok, bib):
    eta = np.array(out["signal"]["eta"])
    ke = np.array(out["signal"]["ke"])
    npl = np.array(out["signal"]["n_planes"])
    tag = f"_wall{out['wall_cm']:g}"
    # 1. acceptance vs eta: >= 3 planes, for three energy bands
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    edges = np.linspace(2.5, 7.0, 31)
    xc = 0.5 * (edges[1:] + edges[:-1])
    for (lo, hi), col, lab in (((1e4, 1e5), GREY, "10-100 GeV"), ((1e5, 1e6), BLUE, "0.1-1 TeV"),
                               ((1e6, 5.1e6), RED, "1-5 TeV")):
        m = (ke >= lo) & (ke < hi)
        num, _ = np.histogram(eta[m & (npl >= 3)], edges)
        den, _ = np.histogram(eta[m], edges)
        f = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        ax.plot(xc, f, color=col, lw=1.0)
        j = int(np.nanargmax(f))
        ax.annotate(lab, (xc[j], f[j]), xytext=(4, 2), textcoords="offset points", color=col,
                    fontsize=7.5)
    ax.set_xlabel(r"muon pseudorapidity $\eta$")
    ax.set_ylabel("fraction crossing\n3 or more tagger planes")
    ax.set_ylim(0, 1.05)
    spines_to_data_range(ax)
    save_pdf(fig, HERE / "figures" / ("tagger_acceptance" + tag))
    plt.close(fig)
    # 2. pointing angle: signal (> 50 GeV) vs background, per crossing, downstream
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    bins = np.logspace(-5, 0.5, 45)
    a_s = sig["alpha"][sig_ok & (sig["ke"] > 5e4)]
    hs, _ = np.histogram(a_s, bins)
    ax.stairs(hs / max(hs.sum(), 1), bins, color=INK, lw=1.0)
    m = bib["side"] == "downstream"
    hb, _ = np.histogram(bib["alpha"][m], bins, weights=bib["w"][m])
    ax.stairs(hb / max(hb.sum(), 1e-30), bins, color=RED, lw=1.0)
    ax.annotate("muons from the IP (> 50 GeV)", (bins[np.argmax(hs)], hs.max() / hs.sum()),
                xytext=(4, 0), textcoords="offset points", color=INK, fontsize=7.5)
    if hb.sum() > 0:
        ax.annotate("nozzle-made muons (downstream)", (bins[np.argmax(hb)], hb.max() / hb.sum()),
                    xytext=(4, 0), textcoords="offset points", color=RED, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("angle between the muon and the line to the IP [rad]")
    ax.set_ylabel("fraction of plane crossings")
    spines_to_data_range(ax)
    save_pdf(fig, HERE / "figures" / ("tagger_pointing" + tag))
    plt.close(fig)
    # 3. background muons per BX on the middle plane vs pointing cut, against signal efficiency
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    cuts = list(out["signal_pointing_eff"])
    eff = np.array([out["signal_pointing_eff"][c] for c in cuts])
    for side, col in (("downstream", RED), ("upstream", GREY)):
        r = next(x for x in out["background"] if x["side"] == side and x["plane"] == 2)
        rate = np.array([r["pointing_per_bx"][c] for c in cuts])
        ok = rate > 0
        ax.plot(eff[ok], rate[ok], color=col, lw=1.0)
        if ok.any():
            ax.annotate(f"{side} nozzle", (eff[ok][-1], rate[ok][-1]), xytext=(-4, 4),
                        textcoords="offset points", color=col, fontsize=7.5, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("efficiency for muons from the IP (> 50 GeV), per plane")
    ax.set_ylabel("nozzle-made muons per bunch\ncrossing passing, middle plane")
    spines_to_data_range(ax)
    save_pdf(fig, HERE / "figures" / ("tagger_rejection" + tag))
    plt.close(fig)


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]]()
