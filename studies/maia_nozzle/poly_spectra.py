"""Spectra of what reaches the detector (flights into the opposite nozzle left out), from the weighted fast runs.

    POOL_N=800 python3 poly_spectra.py hp OUT.png k4geo_r n10y_r p8p_25_1_62_r
"""
import sys

import numpy as np
import pandas as pd

import leak_totals as LT
import poly
import pool as P
import standard_figs as sf

LOOK = {"n10uy_r": ("#C44E52", r"new, filled in, 10$^\circ$"), "p8u_25_1_62_r": ("#3B6EA8", r"new, filled in, 8$^\circ$"), "k4geo_r": ("0.55", r"k4geo default, 10$^\circ$"), "n10y_r": ("#C44E52", r"new, 10$^\circ$"), "p8p_25_1_62_r": ("#3B6EA8", r"new, 8$^\circ$")}
SPEC = (("photons", (22,), 1e-2, 1e3), ("neutrons", (2112,), 1e-8, 1e3), ("electrons and positrons", (11, -11), 1e-1, 1e4))


def spectra(phys, name):
    m, out = np.load(P.OUT / "pool.npz"), {}
    f_p = len(m["e"]) / min(P.N_POOL or 10 ** 9, len(m["e"])) / P.FACTOR
    q = pd.concat(pd.read_csv(poly.OUT / phys / name / t / "run" / "lineage_leaks.csv").assign(f=f_p if t[0] == "p" else 1.0) for t, _, _ in P.pieces())
    t = poly.tip(name) if name != "k4geo_r" else None
    q = q[~LT.far(q, t.t.angle if t else 10.0)]
    for lab, pdg, lo, hi in SPEC:
        e = np.logspace(np.log10(lo), np.log10(hi), int(round(3 * np.log10(hi / lo))) + 1)
        s = q[q.pdg.isin(pdg)]
        out[lab] = e, np.histogram(s.ke_MeV, e, weights=s.weight * s.f)[0] / 2000 * 3
    return out


if __name__ == "__main__":
    phys, png, *names = sys.argv[1:]
    plt, S = sf.plt, {n: spectra(phys, n) for n in names}
    f, axs = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (lab, _, lo, hi) in zip(axs, SPEC):
        for n in names:
            e, h = S[n][lab]
            ax.stairs(np.where(h > 0, h, np.nan), e, color=LOOK[n][0], lw=1.3, baseline=None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(1e-3, 30)
        ax.set_title(lab, loc="left", fontsize=10)
        ax.set_xlabel("kinetic energy [MeV]")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if ax is not axs[0]:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False, which="both")
    axs[0].set_ylabel("per decay and decade of energy")
    for i, n in enumerate(names):
        axs[0].text(0.62, 0.95 - 0.08 * i, LOOK[n][1], color=LOOK[n][0], transform=axs[0].transAxes, fontsize=9, va="top")
    f.savefig(png, dpi=220, bbox_inches="tight")
