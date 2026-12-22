"""Where do the VBF muons go? |eta| and energy of the beam-remnant muons at a
10 TeV muon collider, and what fraction a nozzle tagger could see.

Tree-level MadGraph5_aMC v3.5.17 (sm-no_b_mass), 20k events each, muon
pT > 10 GeV, |eta| < 9, m(mumu) > 150 GeV (removes on-shell Z -> mumu):
  h    mu+ mu- > mu+ mu- h        ZZ fusion
  ww   mu+ mu- > mu+ mu- w+ w-    multiboson, two forward muons
  zz   mu+ mu- > mu+ mu- z z
  wz   mu+ mu- > mu- vm~ w+ z     multiboson, one forward muon
(WW fusion, mu mu > v v h, has no forward muon to tag.)

    python3 vbf_muons.py import DIR   # DIR/<proc>/Events/r1/*.lhe.gz -> results/vbf_muons.npz
    python3 vbf_muons.py table        # results/vbf_muons.json + figures vbf_*
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results"
PROCS = ("h", "ww", "zz", "wz")
LABEL = {"h": "H (ZZ fusion)", "ww": "WW", "zz": "ZZ", "wz": "WZ"}
GREY, INK, BLUE, RED, GREEN = "#777777", "#1f1f1f", "#4c72b0", "#c44e52", "#55a868"
COL = {"h": INK, "ww": RED, "zz": BLUE, "wz": GREEN}
ETA_DET = 2.44
E_MIN = 500.0            # GeV, the detection threshold of arXiv:2411.00096


def read_lhe(path):
    """xsec [fb], muons [event, charge, px, py, pz, E], mass of the X system."""
    mu, mx, xsec = [], [], None
    with gzip.open(path, "rt") as f:
        block, n = None, 0
        for line in f:
            if "Integrated weight" in line:
                xsec = 1e3 * float(line.split(":")[1])
            elif line.startswith("<event>"):
                block = []
            elif line.startswith("</event>"):
                x = np.zeros(4)
                for s in block[1:]:
                    c = s.split()
                    if len(c) < 13 or c[1] != "1":
                        continue
                    pid, p = int(c[0]), np.array([float(v) for v in c[6:10]])
                    if abs(pid) == 13:
                        mu.append([n, -np.sign(pid), *p])
                    elif abs(pid) != 14:
                        x += p
                mx.append(math.sqrt(max(x[3] ** 2 - (x[:3] ** 2).sum(), 0)))
                n, block = n + 1, None
            elif block is not None and not line.startswith("<") and not line.startswith("#"):
                block.append(line)
    return xsec, np.array(mu), np.array(mx)


def import_(d):
    out = {}
    for p in PROCS:
        lhe = next((Path(d) / p / "Events" / "r1").glob("*.lhe.gz"), None)
        if lhe is None:
            print(p, "not generated yet, skipped")
            continue
        xs, mu, mx = read_lhe(lhe)
        out[f"{p}_xsec_fb"], out[f"{p}_mu"], out[f"{p}_mx"] = xs, mu.astype("f4"), mx.astype("f4")
        print(p, f"{xs:.1f} fb", len(mx), "events", len(mu), "muons")
    np.savez_compressed(OUT / "vbf_muons.npz", **out)


def load():
    """{proc: dict(xsec, eta (>0 = along its own beam), e, pt, event, mx)}"""
    f = np.load(OUT / "vbf_muons.npz")
    out = {}
    for p in (p for p in PROCS if f"{p}_mu" in f):
        m = f[f"{p}_mu"].astype(float)
        pt = np.hypot(m[:, 2], m[:, 3])
        eta = np.arcsinh(m[:, 4] / pt)
        mx = f[f"{p}_mx"].astype(float)
        out[p] = {"xsec": float(f[f"{p}_xsec_fb"]), "eta": np.abs(eta), "e": m[:, 5], "pt": pt,
                  "event": m[:, 0].astype(int), "mx": mx, "mu_mx": mx[m[:, 0].astype(int)]}
    return out


def fraction(d, lo, hi, sel=True):
    ok = (d["e"] > E_MIN) & sel
    return float(((d["eta"] > lo) & (d["eta"] < hi) & ok).sum() / np.broadcast_to(sel, ok.shape).sum())


def layouts():
    """(label, eta range with >= 3 planes) of the tagger as built, thinner
    walls, and planes starting closer to the IP."""
    import eta_scan
    import tagger
    out = {"built: 5 cm wall": eta_scan.tagger_reach(5.0, tagger.PLANES)}
    for w in (3.0, 2.0, 1.0):
        out[f"{w:g} cm wall"] = eta_scan.tagger_reach(w, tagger.PLANES)
    late = (400.0, 440.0, 480.0, 520.0, 555.0)
    for w in (2.0, 1.0):
        out[f"{w:g} cm wall, planes at 4-5.55 m"] = eta_scan.tagger_reach(w, late)
    return out


def table():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tufte_helpers import save_pdf, spines_to_data_range
    plt.style.use(str(HERE / "tufte.mplstyle"))
    d = load()
    lay = layouts()
    out = {"layouts": lay, "processes": {}}
    for p, s in d.items():
        samples = {p: True}
        if p != "h":
            samples[f"{p}, m > 1 TeV"] = s["mu_mx"] > 1000
        for name, sel in samples.items():
            sel = np.broadcast_to(sel, s["eta"].shape)
            q = np.quantile(s["eta"][sel], (0.05, 0.25, 0.5, 0.75, 0.95))
            row = {"xsec_fb": s["xsec"] * float((np.ones(len(s["mx"])) if name == p
                                                 else s["mx"] > 1000).mean()),
                   "eta_q05_25_50_75_95": q.tolist(),
                   "e_median_TeV": float(np.median(s["e"][sel]) / 1e3),
                   "e_gt_500": float((s["e"][sel] > E_MIN).mean()),
                   "main_detector": fraction(s, 0, ETA_DET, sel),
                   "beyond_6": fraction(s, 6.0, 99, sel),
                   "gap": fraction(s, ETA_DET, lay["built: 5 cm wall"][0], sel),
                   "layouts": {k: fraction(s, a, b, sel) for k, (a, b) in lay.items()}}
            out["processes"][name] = row
            print(f"{name:14s} {row['xsec_fb']:8.1f} fb  eta 5/50/95% {q[0]:.2f} {q[2]:.2f} {q[4]:.2f}"
                  f"  E med {row['e_median_TeV']:.2f} TeV  main {row['main_detector']:.3f} gap "
                  f"{row['gap']:.3f}  >6 {row['beyond_6']:.3f} | "
                  + "  ".join(f"{v:.2f}" for v in row["layouts"].values()))
    print("layouts:", {k: tuple(round(x, 2) for x in v) for k, v in lay.items()})
    (OUT / "vbf_muons.json").write_text(json.dumps(out, indent=1, default=float))

    bins = np.linspace(0, 8, 41)
    for tag, cut in (("all", 0.0), ("m1TeV", 1000.0)):
        if cut and set(d) <= {"h"}:
            continue
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        top = 0
        for k, p in enumerate(d):
            s = d[p]
            if cut and p == "h":
                continue
            h, _ = np.histogram(s["eta"][s["mu_mx"] > cut], bins)
            h = h / h.sum() / np.diff(bins)
            top = max(top, h.max())
            ax.stairs(h, bins, color=COL[p], lw=1.0, baseline=None)
            ax.annotate(LABEL[p], (0.02, 0.97 - 0.085 * k), xycoords="axes fraction",
                        color=COL[p], fontsize=9.5, va="top")
        import eta_scan
        import tagger
        spans = [("main detector", 0, ETA_DET)] + [
            (f"tagger, {w:g} cm wall", *eta_scan.tagger_reach(w, tagger.PLANES))
            for w in tagger.WALLS]
        for k, (lab, x0, x1) in enumerate(spans):     # coverage bars above the curves
            y = (1.10 + 0.09 * max(k - 1, 0)) * top
            ax.plot([x0, x1], [y, y], color=GREY, lw=2.5, solid_capstyle="butt")
            ax.annotate(lab, (x1, y), xytext=(4, 0), textcoords="offset points",
                        color=GREY, fontsize=8.5, va="center")
        ax.set_xlabel(r"muon $|\eta|$" + (r"   (diboson mass above 1 TeV)" if cut else ""))
        ax.set_ylabel(r"fraction of muons per unit $\eta$")
        spines_to_data_range(ax)
        print(save_pdf(fig, HERE / "figures" / f"vbf_eta_{tag}"))
        plt.close(fig)


if __name__ == "__main__":
    import_(sys.argv[2]) if sys.argv[1] == "import" else table()
