"""Figures for the necked bore from the staged runs (collimate*.py).

    python3 neck_figs.py b024
"""
import json
import sys

import numpy as np

import collimate as col
import standard_figs as sf
import winner

plt, WORK, RES = sf.plt, winner.L.WORK, winner.RES
RED, BLUE = sf.PALETTE[2], sf.PALETTE[1]


def spectra(name):
    runs = [(k, dict(np.load(col.RUNS / p / "result.npz", allow_pickle=True)))
            for k, p in (("k4geo", "k4geo"), ("e030", "e030"), (name, f"bo/{name}"))]
    sf.spectra(runs, sf.n_decays_of(winner.L.SRC, 1833), "neck")


def cones(name):
    """Tracker and ECAL load against the acceptance the cone leaves."""
    bo = {e["tag"]: e for e in json.loads((RES / "collimate_bo.json").read_text())["ranked"]}[name]
    rows = {10: {"trk_total": (bo["ratios"]["trk_total"], bo["sd"][0]), "ecal_n": (bo["ratios"]["ecal_n"], bo["sd"][1])}}
    for a in (8, 7):
        rows[a] = json.loads((RES / f"collimate_{a}deg.json").read_text())[name]["ratios"]
    eta = {a: -np.log(np.tan(np.radians(a) / 2)) for a in rows}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for key, c, lab, dx, dy in (("trk_total", RED, "tracker hits", -0.006, 0), ("ecal_n", BLUE, "ECAL photons", 0.006, 0)):
        x = np.array([eta[a] for a in rows]) + dx
        y, e = np.array([rows[a][key][:2] for a in rows]).T
        ax.errorbar(x, y, e, fmt="o-", color=c, ms=4, lw=0.9, elinewidth=0.7)
        ax.text(eta[7] + 0.025, y[-1], lab, color=c, va="center", fontsize=9)
    ax.plot(eta[10], 1, "o", color=sf.INK, ms=5)
    ax.annotate("k4geo", (eta[10], 1), (7, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set(ylim=(0, 1.05), xlim=(2.41, 2.95), ylabel="load relative to k4geo",
           xlabel=r"$|\eta|$ where the nozzle begins (cone half-angle)")
    ax.set_xticks([eta[a] for a in rows], [f"{eta[a]:.2f}\n({a}$^\\circ$)" for a in rows])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(eta[10], eta[7])
    ax.spines["left"].set_bounds(0, 1)
    sf.save_pdf(fig, sf.OUT / "neck_cones")
    plt.close(fig)


def source():
    """What the upstream tungsten and magnets send to the nozzle."""
    from hepmc_io import read_events
    ke = {22: [], 11: [], 2112: []}
    for e in read_events(winner.L.SRC / "source.hepmc"):
        for q in e["particles"]:
            if abs(q["pdg"]) in ke:
                ke[abs(q["pdg"])].append(q["e"] - q["m"])
    b = np.logspace(-4, 7, 56)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for a, c, lab, x, y in ((22, sf.INK, "photons", 1.4, 280), (11, RED, "electrons, positrons", 2e4, 3.5),
                            (2112, BLUE, "neutrons", 0.13, 1.25)):
        h = np.histogram(ke[a], b)[0] / 2000 / np.diff(np.log10(b))
        nz = np.nonzero(h)[0]
        ax.stairs(h[nz[0]:nz[-1] + 1], b[nz[0]:nz[-1] + 2], color=c, lw=0.9)
        ax.text(x, y, lab, color=c, fontsize=9.5)
    ax.set(xscale="log", yscale="log", xlabel="kinetic energy [MeV]", ylabel="per decay, dN / dlog$_{10}$E")
    ax.minorticks_off()
    sf.spines_to_data_range(ax)
    sf.save_pdf(fig, sf.OUT / "ir_source_spectra")
    plt.close(fig)


def edep(name):
    """Energy map from work/map_<name> (64 events, scaled)."""
    m = np.load(WORK / f"map_{name}" / "map.npz")
    ref = dict(np.load(winner.RUNS / "k4geo" / "result.npz", allow_pickle=True))
    rec = {"edep_rz": m["rz"], "edep_rz_extent": ref["edep_rz_extent"]}
    g = WORK / f"map_{name}" / "c0" / "nozzle.gdml"
    sf.edep_maps([("k4geo", ref), (name, rec)], sf.n_decays_of(winner.L.SRC, 1833), "neck",
                 {"k4geo": winner.RUNS / "k4geo" / "c0" / "nozzle.gdml", name: g})


if __name__ == "__main__":
    n = sys.argv[1]
    spectra(n)
    cones(n)
    source()
    if (WORK / f"map_{n}" / "map.npz").exists():
        edep(n)
