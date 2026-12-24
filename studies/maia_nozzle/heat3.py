"""Deposited energy in k4geo's nozzle, the new one at 10 degrees and the one at 6 degrees, on one scale.

    python3 heat3.py OUT k4geo=k4geo 22c=22c_pipe n6=n6      # label key = run in work/runs_ir_maps

Three panels under each other, same axes, one colour key. Each has the line of its own cone, and r is
stretched against z (the axes say how much is shown). Also the spectra of what emerges, all three.
"""
import json
import sys
from pathlib import Path

import numpy as np

import layers as L
import narrow
import standard_figs as sf

plt = sf.plt
NAMES = {"k4geo": ("k4geo default", 10), "22c": ("new bore", 10), "n6": ("new bore", 6), "c6": ("new bore, solid back", 6)}


def text(ax, key):
    lab, a = NAMES[key]
    ax.text(0.0, 1.02, rf"{lab}, {a}$^\circ$ ($|\eta|$ < {narrow.eta(a):.2f})", transform=ax.transAxes, fontsize=9.5, va="bottom")


def maps(runs, n, stem, png):
    d = {k: sf.density(r, n) for k, (r, _) in runs.items()}
    vmax = max(x[0].max() for x in d.values())
    norm = sf.LogNorm(vmin=vmax * 1e-8, vmax=vmax)
    for view, zlim, rlim in (("tip", (-2.5, 2.5), 30), ("full", (-6.0, 6.0), 60)):
        f, axs = plt.subplots(len(d), 1, figsize=(6.6, 2.05 * len(d)), sharex=True, gridspec_kw={"hspace": 0.28})
        for ax, k in zip(axs, d):
            sf._map(ax, *d[k], norm, "magma_r", sf.outline(runs[k][1]), zlim, rlim)
            text(ax, k)
            if ax is not axs[-1]:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
        cb = f.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="magma_r"), cax=axs[-1].inset_axes([1.015, 0, 0.015, 1]))
        cb.outline.set_visible(False)
        cb.ax.tick_params(width=0.4, length=2, labelsize=8)
        cb.set_label("MeV/cm$^3$ per decay", fontsize=8.5)
        axs[-1].set_xlabel(r"z [m]   (the beam enters from the left)")
        sf.save_pdf(f, sf.OUT / f"{stem}_edep_{view}")
        f.savefig(Path(png) / f"{stem}_edep_{view}.png", dpi=220)
        plt.close(f)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    runs = {}
    for a in sys.argv[2:]:
        k, d = a.split("=")
        w = L.WORK / "runs_ir_maps" / d
        runs[k] = (dict(np.load(w / "result.npz", allow_pickle=True)), sorted((w / "c0").glob("*.gdml"))[0])
    n = sf.n_decays_of(L.SRC, len(runs["k4geo"][0]["edep"]))
    maps(runs, n, "heat3", out)
    lab = {k: f"{NAMES[k][0]}, {NAMES[k][1]}°" for k in runs}
    sf.spectra([(lab[k], r) for k, (r, _) in runs.items()], n, "heat3")
    print({k: round(float(r["edep"].sum() / n / 1e6), 3) for k, (r, _) in runs.items()}, "TeV deposited in the nozzles per decay")
