"""Figures for the MAIA nozzle study -- Tufte style, one panel per PDF.

    python3 plots.py --work work --tag n1200 --best <variant> [--final-tag all]
"""
from __future__ import annotations

import argparse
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
from tufte_helpers import save_pdf, spines_to_data_range  # noqa: E402
import evaluate as ev  # noqa: E402
from hepmc_io import read_events  # noqa: E402
from nozzle import Nozzle, stay_clear  # noqa: E402

GREY = "#9a9a9a"
INK = "#1f1f1f"
ACCENT = "#c44e52"


def _nozzle_from(params):
    p = dict(params)
    p["bore"] = [tuple(b) for b in p["bore"]]
    return Nozzle(**p)


def profile(nz_ref, nz_new, out, zmax=600.0, rmax=None, label_new="optimised"):
    """Half-section r(z) of the bore and outer surface, reference in grey."""
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for nz, col, lw, lab in ((nz_ref, GREY, 1.0, "k4geo"), (nz_new, INK, 1.2, label_new)):
        z = np.linspace(nz.z_tip, min(zmax, nz.z_end), 2000)
        ax.plot(z, [nz.r_bore(x) for x in z], color=col, lw=lw)
        ax.plot(z, [nz.r_out(x) for x in z], color=col, lw=lw)
        if nz.liner_scale > 0:
            zl = z[z >= nz.z_kink]
            ax.plot(zl, [nz.liner_out(x) for x in zl], color=col, lw=0.5)
            ax.plot(zl, [nz.liner_out(x) - nz.liner_t(x) for x in zl], color=col, lw=0.5)
        zl = 0.62 * z[-1]
        ax.annotate(lab, (zl, nz.r_bore(zl)), xytext=(0, 6 if col == INK else -9),
                    textcoords="offset points", color=col, fontsize=8, ha="center",
                    annotation_clip=True)
    zs = np.linspace(15, zmax, 400)
    ax.plot(zs, [stay_clear(x) for x in zs], color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.text(zs[len(zs) // 5], stay_clear(zs[len(zs) // 5]) * 0.55,
            "beam stay-clear", color=GREY, fontsize=7, ha="center", va="top")
    ax.set_xlabel("distance from the IP, z [cm]")
    ax.set_ylabel("radius [cm]")
    if rmax:
        ax.set_ylim(0, rmax)
    ax.set_xlim(0, zmax)
    spines_to_data_range(ax)
    save_pdf(fig, out)
    plt.close(fig)


def leak_vs_z(results, labels, n_decays, out, key="ke", label_z=-3.0, label_dy=None):
    """Energy entering the detector per decay, per 10 cm of z."""
    edges = np.concatenate([-np.logspace(np.log10(600), 0.5, 22), [0],
                            np.logspace(0.5, np.log10(600), 22)]) * 10.0   # mm
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    cols = [GREY, INK, ACCENT]
    for (r, lab), col in zip(zip(results, labels), cols):
        h, _ = np.histogram(r["cx_z"], bins=edges, weights=r["cx_ke"])
        width_cm = np.diff(edges) / 10.0
        y = h / n_decays / width_cm
        ax.step(edges[:-1] / 10.0, np.where(y > 0, y, np.nan), where="post", color=col, lw=1.0)
        # direct label over the upstream cladding, where the curves separate
        centres = 0.5 * (edges[:-1] + edges[1:]) / 10.0
        i = int(np.argmin(np.abs(centres - label_z)))
        dy = (label_dy[len(ax.texts)] if label_dy else (9 if col != GREY else -13))
        ax.annotate(lab, (centres[i], y[i]), xytext=(0, dy), textcoords="offset points",
                    color=col, fontsize=8, ha="center")
    ax.set_ylim(bottom=1e-3)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("log")
    ax.set_xlim(-600, 600)
    ax.set_xticks([-600, -100, -10, 0, 10, 100, 600])
    ax.set_xticklabels(["-600", "-100", "-10", "0", "10", "100", "600"])
    ax.minorticks_off()
    ax.set_xlabel("z where the particle enters the detector [cm]  (beam from the left)")
    ax.set_ylabel("MeV per decay per cm")
    spines_to_data_range(ax)
    save_pdf(fig, out)
    plt.close(fig)


def ratio_dots(table, key, out, order=None, xlabel=None):
    """Cleveland dot plot: paired ratio to k4geo, +-1 sigma, per variant."""
    names = [k for k in (order or table) if k in table and k != "k4geo"]
    names = sorted(names, key=lambda k: table[k][f"ratio_{key}"])
    fig, ax = plt.subplots(figsize=(4.2, 0.28 * len(names) + 0.6))
    y = np.arange(len(names))
    r = np.array([table[k][f"ratio_{key}"] for k in names])
    e = np.array([table[k][f"ratio_{key}_err"] for k in names])
    acc = np.array([abs(table[k]["acceptance_deg"] - table["k4geo"]["acceptance_deg"]) > 0.05
                    for k in names])
    ax.axvline(1.0, color=GREY, lw=0.5)
    if "k4geo_seed2" in table:
        # shower-to-shower reproducibility: k4geo vs k4geo with another seed
        d = abs(table["k4geo_seed2"][f"ratio_{key}"] - 1.0)
        ax.axvspan(1.0 - d, 1.0 + d, color="0.92", lw=0, zorder=0)
    for yi, ri, ei, a in zip(y, r, e, acc):
        col = GREY if a else INK
        ax.plot([ri - ei, ri + ei], [yi, yi], color=col, lw=0.8)
        ax.plot(ri, yi, "o", color=col, ms=3.5, mfc=col if not a else "white")
    ax.set_yticks(y)
    ax.set_yticklabels([_lab(table[k]["label"]) for k in names], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel or f"{key} relative to k4geo")
    ax.set_xscale("log")
    lo, hi = min((r - e).min(), 1.0), max((r + e).max(), 1.0)
    ax.set_xlim(lo / 1.1, hi * 1.1)
    ticks = [t for t in (0.1, 0.2, 0.3, 0.5, 0.8, 1, 1.5, 2, 3, 5, 10) if lo / 1.1 <= t <= hi * 1.1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.spines["bottom"].set_bounds(ticks[0], ticks[-1])
    save_pdf(fig, out)
    plt.close(fig)


def source_spectra(source, n_decays, out):
    """What the final focus sends to the L* plane: dN/dlog10(E) per decay."""
    bins = np.logspace(-1, 7, 49)  # MeV
    sp = {22: [], 11: [], 2112: []}
    for evt in read_events(source):
        if evt["attrs"].get("origin") == "drift":
            continue
        for p in evt["particles"]:
            a = abs(p["pdg"])
            if a in sp:
                sp[a].append(p["e"] - p["m"])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    names = {22: "photons", 11: r"e$^\pm$", 2112: "neutrons"}
    cols = {22: INK, 11: ACCENT, 2112: GREY}
    dl = np.diff(np.log10(bins))[0]
    for a, ke in sp.items():
        if not ke:
            continue
        h, _ = np.histogram(ke, bins=bins)
        y = h / n_decays / dl
        ax.step(bins[:-1], np.where(y > 0, y, np.nan), where="post", color=cols[a], lw=1.0)
        i = np.nanargmax(np.where(y > 0, y, np.nan))
        ax.annotate(names[a], (bins[i], y[i]), xytext=(0, 5), textcoords="offset points",
                    color=cols[a], fontsize=8, ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("kinetic energy at z = -6 m [MeV]")
    ax.set_ylabel(r"per decay per unit log$_{10}E$")
    spines_to_data_range(ax)
    save_pdf(fig, out)
    plt.close(fig)


def _lab(text):
    return text.replace("_", " ")


def tradeoff(table, names, out):
    """Leak (paired ratio to k4geo) against the polar angle the nozzle hides,
    for energy, photons and neutrons."""
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    names = [k for k in names if k in table]
    xs = [table[k]["acceptance_deg"] for k in names]
    for key, lab, col in (("N_gamma", "photons", INK), ("E", "energy", ACCENT),
                          ("N_neutron", "neutrons", GREY)):
        # k4geo is the reference (=1); its bar is the seed-to-seed spread
        ys = [1.0 if k == "k4geo" else table[k][f"ratio_{key}"] for k in names]
        es = [abs(table[k][f"ratio_{key}"] - 1.0) if k == "k4geo" else
              table[k][f"ratio_{key}_err"] for k in names]
        ax.plot(xs, ys, color=col, lw=0.8)
        for x, y, e in zip(xs, ys, es):
            ax.plot([x, x], [y - e, y + e], color=col, lw=0.6)
            ax.plot(x, y, "o", color=col, ms=3)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                    color=col, fontsize=8, va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:.1f}" for x in xs])
    ax.set_xlabel("polar angle hidden by the nozzle [deg]")
    ax.set_ylabel("leak into the detector / k4geo")
    spines_to_data_range(ax)
    save_pdf(fig, out)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--tag", default="n1200")
    ap.add_argument("--stage", default="scan")
    ap.add_argument("--best", default=None)
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--final", action="store_true",
                    help="held-out figures: leak vs z for k4geo, candidate, tip at 10 cm")
    a = ap.parse_args()
    if a.final:
        work, out = Path(a.work), Path(a.out)
        meta = json.loads((work / "source" / "source.json").read_text())
        tag = "from1200_all"
        load = lambda k: dict(np.load(work / "runs" / tag / k / "result.npz", allow_pickle=True))
        ref = load("k4geo")
        n = len(ref["edep"])
        n_dec = n * meta["n_decays"] / meta["n_events"]
        # k4geo shown as its two seeds pooled (each event at weight 1/2)
        ref2 = load("k4geo_seed2")
        pooled = {k: np.concatenate([ref[k], ref2[k]]) for k in ("cx_z", "cx_ke")}
        cand = load("optimised")
        cand2 = load("optimised_seed2")
        cpool = {k: np.concatenate([cand[k], cand2[k]]) for k in ("cx_z", "cx_ke")}
        leak_vs_z([pooled, cpool], ["k4geo", "candidate"], 2 * n_dec,
                  out / "heldout_leak_vs_z")
        from rounds import tip_at, CANDIDATE
        profile(Nozzle(), tip_at(10.0), out / "profile_tip_z10", zmax=150.0, rmax=3.0,
                label_new="tip at 10 cm")
        profile(Nozzle(), CANDIDATE, out / "profile_candidate", label_new="candidate")
        raise SystemExit(0)
    work, out = Path(a.work), Path(a.out)
    meta = json.loads((work / "source" / "source.json").read_text())
    source_spectra(work / "source" / "source.hepmc", meta["n_decays_ff"], out / "source_spectra")
    table = json.loads((work / f"table_{a.stage}_{a.tag}.json").read_text())
    for key, lab in (("E", "energy into the detector, relative to k4geo"),
                     ("N_gamma", "photons into the detector, relative to k4geo"),
                     ("N_neutron", "neutrons into the detector, relative to k4geo")):
        ratio_dots(table, key, out / f"{a.stage}_{key}", xlabel=lab)
    tradeoff(table, ["angle_8deg", "k4geo", "angle_12deg"], out / f"{a.stage}_acceptance")
    if a.best:
        ref = dict(np.load(work / "runs" / a.tag / "k4geo" / "result.npz", allow_pickle=True))
        new = dict(np.load(work / "runs" / a.tag / a.best / "result.npz", allow_pickle=True))
        n = len(ref["edep"])
        n_dec = n * meta["n_decays"] / meta["n_events"]
        leak_vs_z([ref, new], ["k4geo", "optimised"], n_dec, out / f"leak_vs_z_{a.tag}")
        nz_new = _nozzle_from(json.loads(str(new["params"])))
        profile(Nozzle(), nz_new, out / "profile_full")
        profile(Nozzle(), nz_new, out / "profile_tip", zmax=150.0, rmax=3.0)
