"""Figures for the Bayesian optimisation (Tufte style, one panel per PDF).

    python3 bo_plots.py            # after bo.py run / report
"""
from __future__ import annotations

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
import bo  # noqa: E402
import shape  # noqa: E402

GREY, INK, ACCENT = "#9a9a9a", "#1f1f1f", "#c44e52"
OUT = HERE / "figures"
PRETTY = {"z_tip": "tip start", "r_mouth": "mouth radius", "r15": "bore at 15 cm",
          "r30": "bore at 30 cm", "r50": "bore at 50 cm", "r75": "bore at 75 cm",
          "r100": "bore at 100 cm"}


def _data():
    ev = bo._load()
    X = np.array([e["u"] for e in ev])
    y = np.array([e["loss"] for e in ev])
    s2 = np.array([e["var"] for e in ev])
    return ev, X, y, s2


def convergence(ev, X, y, s2, gp):
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    i = np.arange(len(y))
    ax.errorbar(i, y, yerr=np.sqrt(s2), fmt="o", ms=3, color=INK, ecolor=GREY, elinewidth=0.6)
    ax.axhline(0.0, color=GREY, lw=0.5)
    # surrogate's best (posterior mean over evaluated points) after each batch
    mu = gp.predict(X)
    best = [mu[:k].min() for k in range(1, len(y) + 1)]
    ax.step(i, best, where="post", color=ACCENT, lw=1.0)
    ax.annotate("surrogate best so far", (i[-1], best[-1]), xytext=(4, -10),
                textcoords="offset points", color=ACCENT, fontsize=8, ha="right")
    ax.annotate("k4geo = 0", (i[-1], 0.0), xytext=(0, 3), textcoords="offset points",
                color=GREY, fontsize=7, ha="right", va="bottom")
    ax.axvline(11.5, color=GREY, lw=0.4, ls=(0, (2, 2)))
    ax.set_xlabel("evaluation (first 12: k4geo + Sobol design)")
    ax.set_ylabel("loss  log(leak / k4geo)")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "bo_convergence")
    plt.close(fig)


def sensitivity(gp):
    ls = gp.kernel_.k2.length_scale
    order = np.argsort(ls)[::-1]
    fig, ax = plt.subplots(figsize=(3.8, 2.4))
    yv = np.arange(len(ls))
    for yi, j in zip(yv, order):
        ax.plot([0, 1.0 / ls[j]], [yi, yi], color=GREY, lw=0.6)
        ax.plot(1.0 / ls[j], yi, "o", color=INK, ms=3.5)
    ax.set_yticks(yv)
    ax.set_yticklabels([PRETTY[shape.NAMES[j]] for j in order], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("1 / lengthscale  (how fast the loss changes across the range)")
    save_pdf(fig, OUT / "bo_sensitivity")
    plt.close(fig)


def slices(gp, u_best):
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    t = np.linspace(0, 1, 101)
    ls = gp.kernel_.k2.length_scale
    keep = np.argsort(ls)[:4]          # the four most influential parameters
    cols = [INK, ACCENT, "#4c72b0", "#55a868"]
    for j, col in zip(keep, cols):
        U = np.tile(u_best, (len(t), 1))
        U[:, j] = t
        mu = gp.predict(U)
        ax.plot(t, mu, color=col, lw=1.0)
        ax.plot(u_best[j], gp.predict(u_best[None])[0], "o", color=col, ms=3)
        k = int(np.argmax(mu))
        ax.annotate(PRETTY[shape.NAMES[j]], (t[k], mu[k]), xytext=(0, 4),
                    textcoords="offset points", color=col, fontsize=8, ha="center")
    ax.axhline(0.0, color=GREY, lw=0.5)
    ax.set_xlabel("parameter, scaled to its allowed range (0 = smallest)")
    ax.set_ylabel("surrogate loss")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "bo_slices")
    plt.close(fig)


def profiles(ev, gp, X, u_best):
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    z = np.linspace(0, 100, 400)
    ax.plot(z, [shape.r_out(x) for x in z], color=GREY, lw=0.5)
    ax.text(70, shape.r_out(70) * 0 + 1.85, "", fontsize=7)
    mu = gp.predict(X)
    for i in np.argsort(mu)[1:4]:      # next-best evaluated shapes, faint
        tip = shape.Tip(**ev[i]["tip"])
        b = tip.bore()
        ax.plot([p[0] for p in b], [p[1] for p in b], color=GREY, lw=0.6, alpha=0.7)
    k4 = shape.Tip().bore()
    ax.plot([p[0] for p in k4], [p[1] for p in k4], color=INK, lw=1.0)
    best = bo.to_tip(u_best).bore()
    ax.plot([p[0] for p in best], [p[1] for p in best], color=ACCENT, lw=1.4)
    ax.annotate("k4geo", (k4[-2][0], k4[-2][1]), xytext=(0, -11), textcoords="offset points",
                color=INK, fontsize=8, ha="center")
    ax.annotate("optimum", (best[-2][0], best[-2][1]), xytext=(0, 5), textcoords="offset points",
                color=ACCENT, fontsize=8, ha="center")
    ax.plot([15, 100], [shape.R_FLOOR] * 2, color=GREY, lw=0.5, ls=(0, (2, 2)))
    ax.set_ylim(0, 2.0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("distance from the IP, z [cm]")
    ax.set_ylabel("bore radius [cm]")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "bo_profile")
    plt.close(fig)


if __name__ == "__main__":
    ev, X, y, s2 = _data()
    gp = bo.fit_gp(X, y, s2)
    rep = json.loads((bo.BO / "report.json").read_text()) if (bo.BO / "report.json").exists() else None
    u_best = np.array(rep["surrogate_minimum"]["u"]) if rep else X[int(np.argmin(gp.predict(X)))]
    convergence(ev, X, y, s2, gp)
    sensitivity(gp)
    slices(gp, u_best)
    profiles(ev, gp, X, u_best)
    print("wrote", sorted(p.name for p in OUT.glob("bo_*.pdf")))
