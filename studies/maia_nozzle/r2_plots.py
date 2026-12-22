"""Figures for round 2 (Tufte style, one panel per PDF).

    python3 r2_plots.py     # after round2.py run / report
"""
from __future__ import annotations

import json
import math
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
import round2 as r2  # noqa: E402
import shape  # noqa: E402

GREY, INK, BLUE, ACCENT = "#9a9a9a", "#1f1f1f", "#4c72b0", "#c44e52"
OUT = HERE / "figures"
TOP = 0.6          # losses above this are drawn as ticks on the top edge


def _ratio(L):
    return math.exp(L)


def convergence(evals, gp):
    """Occupancy (as a ratio to k4geo) of each evaluation, log axis, with the
    surrogate's best-so-far; catastrophic shapes are ticks on the top edge."""
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    y = np.array([e["loss"] for e in evals])
    X = np.array([e["u"] for e in evals])
    i = np.arange(len(y))
    on = y <= TOP
    ok = np.array([r2.feasible(u) for u in X])
    ax.plot(i[on & ok], np.exp(y[on & ok]), "o", ms=3, color=INK)
    ax.plot(i[on & ~ok], np.exp(y[on & ~ok]), "o", ms=3, mfc="white", mec=GREY, mew=0.6)
    if (on & ~ok).any():
        j = np.where(on & ~ok)[0][int(np.argmin(y[on & ~ok]))]
        ax.annotate("open: bore inside the\n5-sigma beam, not usable", (j, math.exp(y[j])),
                    xytext=(-6, 0), textcoords="offset points", color=GREY, fontsize=7,
                    ha="right", va="center")
    ax.plot(i[~on], np.full((~on).sum(), math.exp(TOP)), "|", ms=7, color=GREY)
    if (~on).any():
        ax.annotate(f"{(~on).sum()} off scale (bore closed onto the core)",
                    (i[~on][0], math.exp(TOP)), xytext=(3, -10), textcoords="offset points",
                    color=GREY, fontsize=7)
    mu = np.where(ok, gp.predict(X), np.inf)  # squashed scale; monotone in the loss
    best = [int(np.argmin(mu[:k])) for k in range(1, len(y) + 1)]
    ax.step(i, np.exp(y[best]), where="post", color=ACCENT, lw=1.0)
    ax.annotate("best legal shape so far", (i[-1], math.exp(y[best[-1]])), xytext=(0, 4),
                textcoords="offset points", color=ACCENT, fontsize=8, ha="right")
    ax.axhline(1.0, color=GREY, lw=0.5)
    ax.annotate("k4geo", (i[-1], 1.0), xytext=(0, 3), textcoords="offset points",
                color=GREY, fontsize=7, ha="right", va="bottom")
    ax.axvline(7.5, color=GREY, lw=0.4, ls=(0, (2, 2)))
    ax.set_yscale("log")
    ax.set_yticks([0.3, 0.5, 1.0, 1.8])
    ax.set_yticklabels(["0.3", "0.5", "1", "1.8"])
    ax.minorticks_off()
    ax.set_xlabel("evaluation (first 8: k4geo, e030, robust, 5 Sobol)")
    ax.set_ylabel("tracker + ECAL occupancy\n(ratio to k4geo)")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "r2_convergence")
    plt.close(fig)


def _xy(t: r2.Tip2):
    b = t.bore()
    return [p[0] for p in b], [p[1] for p in b]


def profiles(evals, best_tag):
    """Bore radius vs z to 2 m: k4geo, e030 and the round-2 best, with the
    tungsten's outer surface faint for scale."""
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    e030 = json.loads((HERE / "results" / "bo_evals.json").read_text())
    e030 = shape.Tip(**next(e for e in e030 if e["tag"] == "e030")["tip"])
    best = next(e for e in evals if e["tag"] == best_tag)["tip"]
    best = r2.Tip2(best["z_tip"], best["r_mouth"], tuple(best[f"r{z:g}"] for z in r2.Z_CTRL))
    for t, col, lw, lab, k, dy in ((r2.from_round1(shape.Tip()), INK, 0.8, "k4geo", 3, -11),
                                   (r2.from_round1(e030), BLUE, 1.0, "e030 (round 1)", 2, 5),
                                   (best, ACCENT, 1.5, f"round 2 ({best_tag})", 6, 5)):
        z, r = _xy(t)
        ax.plot(z, r, color=col, lw=lw)
        ax.annotate(lab, (z[k], r[k]), xytext=(2, dy), textcoords="offset points",
                    color=col, fontsize=8)
    zs = np.linspace(15, 200, 60)
    ax.plot(zs, [r2.nzm.stay_clear(q) for q in zs], color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.annotate("5-sigma beam", (172, r2.nzm.stay_clear(172)), xytext=(0, -5),
                textcoords="offset points", color=GREY, fontsize=7, ha="center", va="top")
    ax.plot([100, 100], [0, 2.0], color=GREY, lw=0.4, ls=(0, (2, 2)))
    ax.annotate("round-1 cut", (100, 2.0), xytext=(2, -2), textcoords="offset points",
                color=GREY, fontsize=7, va="top")
    ax.set_ylim(0, 2.05)
    ax.set_xlim(0, 200)
    ax.set_xlabel("distance from the IP, z [cm]")
    ax.set_ylabel("bore radius [cm]")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "r2_profile")
    plt.close(fig)


if __name__ == "__main__":
    evals = r2._evals()
    X = np.array([e["u"] for e in evals])
    y = np.array([e["loss"] for e in evals])
    gp = r2.fit_gp(X, y, np.array([e["var"] for e in evals]))
    rep = json.loads((r2.R2 / "report.json").read_text()) if (r2.R2 / "report.json").exists() \
        else None
    best_tag = rep["best"][0]["tag"] if rep else evals[int(np.argmin(y))]["tag"]
    convergence(evals, gp)
    profiles(evals, best_tag)
    print("wrote r2_convergence, r2_profile; best", best_tag)
