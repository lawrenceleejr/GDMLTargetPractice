"""Occupancy against tungsten mass for every design simulated in full on
fresh decays (results/occupancy_fresh.json).  One panel, Tufte style:
range-frame axes, direct labels, no legend, no grid.

    python3 mass_fig.py      # -> figures/occupancy_vs_mass.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nozzle as nzm
import shape

HERE = Path(__file__).resolve().parent
RHO = 18.0   # g/cm^3, tungsten heavy alloy (as mass.py)


def masses():
    """Tonnes of tungsten per nozzle, keyed like occupancy_fresh.json."""
    e030 = json.loads((HERE / "results" / "bo_evals.json").read_text())
    e030 = shape.Tip(**next(e for e in e030 if e["tag"] == "e030")["tip"])
    robust = shape.Tip(**json.loads((HERE / "results" / "bo_report.json").read_text())
                       ["robust_minimum"]["tip"])
    t = lambda tip, back=None: shape.TipNozzle(tip, "", back).tungsten_volume_l() * RHO / 1e3
    return {"k4geo": t(shape.Tip()),
            "e030 (10 deg)": t(e030),
            "robust optimum": t(robust),
            "e030, back 45 cm": t(e030, nzm.Nozzle(r_end=45.0)),
            "e030, back 35 cm": t(e030, nzm.Nozzle(r_end=35.0)),
            "e030, back 25 cm": t(e030, nzm.Nozzle(r_end=25.0)),
            "e030, 12.5 deg": t(e030, nzm.Nozzle(angle_deg=12.5)),
            "e030, 15 deg": t(e030, nzm.Nozzle(angle_deg=15.0))}


LABEL = {"k4geo": "k4geo", "e030 (10 deg)": "e030", "robust optimum": "robust",
         "e030, back 45 cm": "back 45 cm", "e030, back 35 cm": "back 35 cm",
         "e030, back 25 cm": "back 25 cm", "e030, 12.5 deg": "12.5° cone",
         "e030, 15 deg": "15° cone"}


def main():
    occ = json.loads((HERE / "results" / "occupancy_fresh.json").read_text())
    m = masses()
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    xs, ys = [], []
    for k, lab in LABEL.items():
        if k not in occ:
            continue
        r = occ[k]["ratios"]
        y = 0.5 * (r["trk_total"][0] + r["ecal_n"][0])
        e = 0.5 * (r["trk_total"][1] ** 2 + r["ecal_n"][1] ** 2) ** 0.5
        x = m[k]
        xs.append(x), ys.append(y)
        grey = k in ("k4geo", "robust optimum")
        c = "0.55" if grey else "black"
        ax.plot([x, x], [y - e, y + e], color=c, lw=0.6)
        ax.plot(x, y, "o", ms=3.2, color=c, mec="white", mew=0.5)
        dx, ha = (0.5, "left")
        if lab in ("back 25 cm", "back 35 cm", "back 45 cm"):
            dx, ha, va = 0.0, "center", "top"
            ax.annotate(lab.replace("back ", "back\n"), (x, y + e),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=c, linespacing=0.95)
            continue
        ax.annotate(lab, (x, y), xytext=(5, 0), textcoords="offset points",
                    ha=ha, va="center", fontsize=7.5, color=c)
    # one horizontal rule: the e030 level, which every lighter back section keeps
    y030 = 0.5 * (occ["e030 (10 deg)"]["ratios"]["trk_total"][0]
                  + occ["e030 (10 deg)"]["ratios"]["ecal_n"][0])
    ax.axhline(y030, color="0.8", lw=0.5, zorder=0)
    ax.set_xlabel("tungsten per nozzle (t)")
    ax.set_ylabel("tracker + ECAL occupancy\n(mean ratio to k4geo)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(min(xs), max(xs))
    ax.spines["left"].set_bounds(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([round(v) for v in (min(xs), 13, 20, 28, max(xs))])
    ax.set_xlim(min(xs) - 1.5, max(xs) + 5)
    fig.tight_layout()
    out = HERE / "figures" / "occupancy_vs_mass.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    for k in LABEL:
        print(f"{LABEL[k]:12s} {m[k]:5.1f} t")


if __name__ == "__main__":
    main()
