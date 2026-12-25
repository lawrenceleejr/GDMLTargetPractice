"""Deposited energy in k4geo's nozzle, the new one at 10 degrees and the one at 6 degrees, on one scale.

    python3 heat3.py OUT k4geo=k4geo 22c=22c_pipe n6=n6      # label key = run in work/runs_ir_maps

Three panels under each other, same axes, one colour key; then the ratios new / k4geo and 6 / 10
degrees the same way (cells with less than 1e-6 of the peak in both are left white). r is stretched
against z. Also the single maps, ratios and spectra as PDFs (standard_figs.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

import layers as L
import narrow
import standard_figs as sf

plt = sf.plt
NAMES = {"k4geo": ("k4geo default", 10), "22c": ("new bore", 10), "n6": ("new bore", 6), "c6": ("new bore, solid back", 6),
         "k4geo_r": ("k4geo default", 10), "new10": ("new bore", 10), "fill10": ("new, filled in", 10), "ring10": ("new, with pockets", 10), "fill8": ("new, filled in", 8), "new8": ("new bore, more polyethylene", 8), "n6y": ("new bore", 6), "stub10": ("new", 10), "stub8": ("new", 8)}


def text(ax, key):
    lab, a = NAMES[key]
    ax.text(0.0, 1.02, rf"{lab}, {a}$^\circ$ ($|\eta| <$ {narrow.eta(a):.2f})", transform=ax.transAxes, fontsize=9.5, va="bottom")


def pipe(ax, gdml, label):
    """The beam pipe in grey, so that nobody takes it for a part of the nozzle."""
    z, r = sf.pipe(gdml)
    ax.plot(z / 100, r, color="0.55", lw=0.6)
    if label:
        ax.annotate("beryllium beam pipe, 1 mm", (0, r.max() + 0.2), (0, 13), ha="center", fontsize=7.5, color="0.4", arrowprops=dict(arrowstyle="-", color="0.6", lw=0.4))


def maps(runs, n, stem, png):
    d = {k: sf.density(r, n) for k, (r, _) in runs.items()}
    vmax = max(x[0].max() for x in d.values())
    norm = sf.LogNorm(vmin=vmax * 1e-8, vmax=vmax)
    for view, zlim, rlim in (("tip", (-2.5, 2.5), 30), ("full", (-6.0, 6.0), 60)):
        f, axs = plt.subplots(len(d), 1, figsize=(6.6, 2.05 * len(d)), sharex=True, gridspec_kw={"hspace": 0.28})
        axs = np.atleast_1d(axs)
        for ax, k in zip(axs, d):
            sf._map(ax, *d[k], norm, "magma_r", sf.outline(runs[k][1]), zlim, rlim)
            text(ax, k)
            pipe(ax, runs[k][1], ax is axs[0] and view == "tip")
            if ax is not axs[-1]:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
        cb = f.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="magma_r"), cax=axs[-1].inset_axes([1.015, 0, 0.015, 1]))
        cb.outline.set_visible(False)
        cb.ax.tick_params(width=0.4, length=2, labelsize=8)
        cb.set_label("MeV/cm$^3$ per decay", fontsize=8.5)
        axs[-1].set_xlabel(r"z [m]   (the beam enters from the left)")
        f.savefig(Path(png) / f"{stem}_edep_{view}.png", dpi=220)
        plt.close(f)


def ratios(runs, n, stem, png):
    """Each design over k4geo, and the last over the one before: blue less energy, red more."""
    d = {k: sf.density(r, n) for k, (r, _) in runs.items()}
    ks = list(d)
    pairs = [(k, ks[0]) for k in ks[1:]] + ([(ks[-1], ks[-2])] if len(ks) > 2 else [])
    nrm = sf.TwoSlopeNorm(vcenter=0.0, vmin=-2.0, vmax=2.0)
    fl = d[ks[0]][0].max() * 1e-6
    name = lambda k: rf"{NAMES[k][0]}, {NAMES[k][1]}$^\circ$"
    for view, zlim, rlim in (("tip", (-2.5, 2.5), 30), ("full", (-6.0, 6.0), 60)):
        f, axs = plt.subplots(len(pairs), 1, figsize=(6.6, 2.05 * len(pairs)), sharex=True, gridspec_kw={"hspace": 0.28})
        axs = np.atleast_1d(axs)
        for ax, (a, b) in zip(axs, pairs):
            (x, r, z), y = d[a], d[b][0]
            q = np.where((x > fl) | (y > fl), np.log10(np.maximum(x, fl) / np.maximum(y, fl)), np.nan)
            sf._map(ax, np.ma.masked_invalid(q), r, z, nrm, "RdBu_r", sf.outline(runs[a][1]), zlim, rlim)
            pipe(ax, runs[a][1], ax is axs[0] and view == "tip")
            ax.text(0.0, 1.02, f"{name(a)}  /  {name(b)}", transform=ax.transAxes, fontsize=9.5, va="bottom")
            if ax is not axs[-1]:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
        cb = f.colorbar(plt.cm.ScalarMappable(norm=nrm, cmap="RdBu_r"), cax=axs[-1].inset_axes([1.015, 0, 0.015, 1]), ticks=[-2, -1, 0, 1, 2])
        cb.ax.set_yticklabels(["1/100", "1/10", "same", r"$\times$10", r"$\times$100"], fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(width=0.4, length=2)
        cb.set_label("deposited energy", fontsize=8.5)
        axs[-1].set_xlabel(r"z [m]   (the beam enters from the left)")
        f.savefig(Path(png) / f"{stem}_ratio_{view}.png", dpi=220)
        plt.close(f)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    runs = {}
    for a in sys.argv[2:]:
        k, d = a.split("=")
        w, m = L.WORK / "runs_ir_maps" / d, L.WORK / "maps" / f"{d}.npz"          # m: poly.py maps, no spectra
        runs[k] = (dict(np.load(m if m.exists() and not (w / "result.npz").exists() else w / "result.npz", allow_pickle=True)), sorted((w / "c0").glob("*.gdml"))[0])
    n = sf.n_decays_of(L.SRC, sum(c[2] for c in L.chunks()[0]))
    maps(runs, n, "heat3", out)
    ratios(runs, n, "heat3", out)
    lab = {k: f"{NAMES[k][0]}, {NAMES[k][1]}°" for k in runs}
    sf.edep_maps([(lab[k], r) for k, (r, _) in runs.items()], n, "heat3", {lab[k]: g for k, (_, g) in runs.items()})
    if any("cx_ke" not in r for r, _ in runs.values()):
        sys.exit()
    sf.spectra([(lab[k], r) for k, (r, _) in runs.items()], n, "heat3")
    print({k: round(float(r["edep"].sum() / n / 1e6), 3) for k, (r, _) in runs.items()}, "TeV deposited in the nozzles per decay")
