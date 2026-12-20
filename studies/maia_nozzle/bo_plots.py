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


W = {"N_gamma": 1.0, "N_neutron": 1.0, "E": 0.0}
NOISE_SD = 0.03


def _data():
    ev = bo._load()
    X, y, s2 = bo.xy(ev, W, NOISE_SD)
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
    ax.set_ylabel("loss  log(photons + neutrons, rel. k4geo)")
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


def _bore_xy(tip):
    b = tip.bore()
    z = [p[0] for p in b]
    r = [p[1] for p in b]
    if r[-1] > shape.R_FLOOR + 1e-6:          # the step onto the k4geo 3 mm waist
        z.append(shape.Z_CUT)
        r.append(shape.R_FLOOR)
    z.append(110.0)
    r.append(shape.R_FLOOR + (1.78 - 0.3) / 495.0 * 10.0)
    return z, r


def profiles(ev, gp, X, u_robust, best_tag):
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    mu = gp.predict(X)
    for i in np.argsort(mu)[:6]:              # other good evaluated shapes, faint
        if ev[i]["tag"] == best_tag:
            continue
        z, r = _bore_xy(shape.Tip(**ev[i]["tip"]))
        ax.plot(z, r, color=GREY, lw=0.5, alpha=0.6)
    for tip, col, lw, lab, k, dy in (
            (shape.Tip(), INK, 1.0, "k4geo", 4, -11),
            (shape.Tip(**next(e for e in ev if e["tag"] == best_tag)["tip"]), "#4c72b0", 1.0,
             f"best evaluated ({best_tag})", 4, 5),
            (bo.to_tip(u_robust), ACCENT, 1.5, "robust optimum", 2, -12)):
        z, r = _bore_xy(tip)
        ax.plot(z, r, color=col, lw=lw)
        ax.annotate(lab, (z[k], r[k]), xytext=(2, dy), textcoords="offset points",
                    color=col, fontsize=8)
    ax.plot([15, 110], [shape.R_FLOOR] * 2, color=GREY, lw=0.5, ls=(0, (2, 2)))
    ax.set_ylim(0, 2.0)
    ax.set_xlim(0, 110)
    ax.set_xlabel("distance from the IP, z [cm]   (the k4geo block continues past 100 cm)")
    ax.set_ylabel("bore radius [cm]")
    spines_to_data_range(ax)
    save_pdf(fig, OUT / "bo_profile")
    plt.close(fig)


if __name__ == "__main__":
    ev, X, y, s2 = _data()
    gp = bo.fit_gp(X, y, s2)
    rep = json.loads((bo.BO / "report.json").read_text()) if (bo.BO / "report.json").exists() else None
    u_rob = np.array(rep["robust_minimum"]["u"])
    best_tag = rep["best_by_surrogate"][0]["tag"]
    convergence(ev, X, y, s2, gp)
    sensitivity(gp)
    slices(gp, u_rob)
    profiles(ev, gp, X, u_rob, best_tag)
    print("wrote", sorted(p.name for p in OUT.glob("bo_*.pdf")))
