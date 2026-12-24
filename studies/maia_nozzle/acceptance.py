"""What a 6 degree nozzle adds to the physics of the main detector at 10 TeV.

Tree-level events (physics_gen.sh), beams of 5 TeV. Acceptance: every visible decay product inside |eta| < 2.44
(10 degrees) or 2.95 (6 degrees) and above pT 20 GeV (quarks), 10 GeV (leptons, photons). Higgs decays are
isotropic in its rest frame (exact for a scalar; ZZ* with the tree-level mass spectrum, its spin
correlations left out). No shower, no detector: efficiencies cancel in the gain as long as the new
region measures as well as the old. The tagging of muons inside the nozzle is not part of this.

    python3 acceptance.py import DIR      # DIR/<proc>/Events/r1/*.lhe.gz -> results/acceptance_events.npz
    python3 acceptance.py table [8]       # results/acceptance.json (6 degrees), acceptance_8deg.json
    python3 acceptance.py fig OUT         # acceptance_gain.png, acceptance_curve.png, vbf_central_muons.png
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NPZ = HERE / "results" / "acceptance_events.npz"
LUMI = 1e4                                         # 10 ab^-1 in fb^-1
ETA = {"10": -math.log(math.tan(math.radians(5))), "6": -math.log(math.tan(math.radians(3)))}
MH, MZ, GZ = 125.0, 91.19, 2.495
BR = {"bb": 0.582, "tautau": 0.0627, "gamgam": 2.27e-3, "mumu": 2.18e-4, "4l": 1.24e-4}   # 4l: e and mu
rng = np.random.default_rng(5)


def import_(d):
    out = {}
    for f in sorted(Path(d).glob("*/Events/r1/*.lhe.gz")):
        p, ev, xs = f.parts[-4], [], None
        with gzip.open(f, "rt") as g:
            b = None
            for line in g:
                if "Integrated weight" in line:
                    xs = 1e3 * float(line.split(":")[1])
                elif line.startswith("<event>"):
                    b = []
                elif line.startswith("</event>"):
                    ev.append([[float(c[0]), *map(float, c[6:10])] for c in (s.split() for s in b[1:]) if len(c) > 12 and c[1] == "1"])
                    b = None
                elif b is not None and line[0] not in "<#":
                    b.append(line)
        a = np.array(ev, dtype="f4")               # [event, particle, (pdg, px, py, pz, E)], same order in every event?
        assert (np.sort(np.abs(a[:, :, 0]), 1) == np.sort(np.abs(a[0, :, 0]))).all() or p in ("vvww", "vvzz"), p
        out[p], out[p + "_xsec"] = a, xs
        print(p, f"{xs:.4g} fb", a.shape)
    np.savez_compressed(NPZ, **out)


def boost(p, by):
    """p [n, 4] (px, py, pz, E) from the rest frame of by to the frame by is given in."""
    m = np.sqrt(np.maximum(by[:, 3] ** 2 - (by[:, :3] ** 2).sum(1), 1e-9))
    e = (p[:, 3] * by[:, 3] + (p[:, :3] * by[:, :3]).sum(1)) / m
    return np.c_[p[:, :3] + by[:, :3] * ((p[:, 3] + e) / (by[:, 3] + m))[:, None], e]


def two(parent, m, m1=0.0, m2=0.0):
    """Isotropic decay of parent [n, 4] of mass m into m1 and m2."""
    n = len(parent)
    c, f = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    m, m1, m2 = (np.broadcast_to(x, n) for x in (m, m1, m2))
    k = np.sqrt(np.maximum((m * m - (m1 + m2) ** 2) * (m * m - (m1 - m2) ** 2), 0)) / (2 * m)
    s = np.sqrt(1 - c * c)
    q = k[:, None] * np.c_[s * np.cos(f), s * np.sin(f), c]
    return boost(np.c_[q, np.hypot(k, m1)], parent), boost(np.c_[-q, np.hypot(k, m2)], parent)


def zz_masses(n):
    """(m1, m2) of H -> Z Z* from its tree-level spectrum, by rejection."""
    out = np.empty((0, 2))
    while len(out) < n:
        a = np.sqrt(np.clip(MZ ** 2 + MZ * GZ * np.tan(rng.uniform(-1.5, 1.45, 400000)), 1, None))   # Breit-Wigner in m^2
        b = rng.uniform(4, 80, len(a))
        ok = a + b < MH
        a, b = a[ok], b[ok]
        lam = (1 - ((a + b) / MH) ** 2) * (1 - ((a - b) / MH) ** 2)
        w = np.sqrt(lam) * (lam + 12 * (a * b) ** 2 / MH ** 4) * b ** 3 / ((b * b - MZ ** 2) ** 2 + (MZ * GZ) ** 2)
        k = rng.uniform(0, w.max(), len(w)) < w
        out = np.r_[out, np.c_[a, b][k]]
    return out[:n]


def eta_pt(p):
    pt = np.hypot(p[..., 0], p[..., 1])
    return np.abs(np.arcsinh(p[..., 2] / np.maximum(pt, 1e-9))), pt


def reach(parts, ptmin):
    """Per event the |eta| that holds all of its parts; inf where one is below ptmin."""
    e, pt = eta_pt(np.stack(parts, 1))
    return np.where((pt > ptmin).all(1), e.max(1), np.inf)


def higgs(h, mode):
    if mode == "4l":
        m = zz_masses(len(h))
        a, b = two(h, MH, m[:, 0], m[:, 1])
        return [*two(a, m[:, 0]), *two(b, m[:, 1])]
    return list(two(h, MH, *{"bb": (4.7, 4.7), "tautau": (1.777, 1.777), "gamgam": (0, 0), "mumu": (0.106, 0.106)}[mode]))


def channels():
    """{key: (label, group, cross section x BR [fb], |eta| each event needs)}"""
    f = np.load(NPZ)
    pick = lambda p, ids: [f[p][:, i, 1:].astype(float) for i in range(f[p].shape[1]) if abs(f[p][0, i, 0]) in ids]
    out = {}
    if "vvh" in f:
        h, xs = np.repeat(pick("vvh", (25,))[0], 5, 0), float(f["vvh_xsec"])
        for m, lab, pt in (("bb", "H to bb", 20), ("tautau", r"H to $\tau\tau$", 20), ("gamgam", r"H to $\gamma\gamma$", 10),
                           ("mumu", r"H to $\mu\mu$", 10), ("4l", r"H to 4 leptons", 5)):
            out["h_" + m] = (lab, "higgs", xs * BR[m], reach(higgs(h, m), pt))
    for p, k, lab, br in (("vvhh", 2, "HH to 4b", BR["bb"] ** 2), ("vvhhh", 3, "HHH to 6b", BR["bb"] ** 3)):
        if p in f:
            hs = [np.repeat(x, 5, 0) for x in pick(p, (25,))]
            out[p[2:]] = (lab, "higgs", float(f[p + "_xsec"]) * br, reach([q for x in hs for q in higgs(x, "bb")], 20))
    if "vvww" in f:
        out["ww"] = ("WW to 4 quarks", "multiboson", float(f["vvww_xsec"]), reach(pick("vvww", (1, 2, 3, 4, 5)), 20))
        q = np.sum(pick("vvww", (1, 2, 3, 4, 5)), 0)
        m = np.sqrt(np.maximum(q[:, 3] ** 2 - (q[:, :3] ** 2).sum(1), 0)) > 1000
        out["ww_1tev"] = ("WW to 4 quarks, above 1 TeV", "multiboson", float(f["vvww_xsec"]) * m.mean(), out["ww"][3][m])
    if "vvzz" in f:
        out["zz"] = ("ZZ to 4 leptons", "multiboson", float(f["vvzz_xsec"]), reach(pick("vvzz", (11, 13)), 10))
    if "vvtt" in f:
        out["tt"] = ("tt (both tops)", "top", float(f["vvtt_xsec"]), reach(pick("vvtt", (6,)), 0))
    # forward muons that reach the main detector: the smallest |eta| (one muon) and the largest (both)
    if "mmh" in f:
        mu = np.stack(pick("mmh", (13,)), 1)
        e, _ = eta_pt(mu)
        h, xs = pick("mmh", (25,))[0], float(f["mmh_xsec"])
        bb = reach(higgs(h, "bb"), 20)
        out["mmh_1"] = (r"ZZ to H, $\geq$1 muon seen", "muon", xs, e.min(1))
        out["mmh_1bb"] = (r"ZZ to H to bb, $\geq$1 muon and both b seen", "muon", xs * BR["bb"], np.maximum(e.min(1), bb))
        out["mmh_2"] = ("ZZ to H, both muons seen", "muon", xs, e.max(1))
    import vbf_muons
    s = vbf_muons.load()["wz"]
    o = np.argsort(s["event"])
    out["wz_1"] = ("WZ, the scattered muon seen", "muon", s["xsec"], s["eta"][o])
    return out


def table(deg=6.0):
    """10 degrees against deg; 'acc6' and 'events6' are at deg (results/acceptance_<deg>deg.json unless 6)."""
    narrow, out = -math.log(math.tan(math.radians(deg / 2))), {}
    for k, (lab, g, xs, need) in channels().items():
        a, b = (need < ETA["10"]), (need < narrow)
        n = len(need) / (5 if g == "higgs" else 1)            # decays reused: 5 per generated Higgs
        A, B = a.mean(), b.mean()
        gain = B / A if A else math.inf
        # the 10 degree events are a subset of the 6 degree ones
        err = math.sqrt((B - A) / n * (1 + (B - A) / A)) / A if A else math.nan
        out[k] = {"label": lab, "group": g, "xsec_br_fb": xs, "acc10": A, "acc6": B, "gain": gain, "gain_err": err,
                  "events10": xs * A * LUMI, "events6": xs * B * LUMI, "error_shrinks_to": 1 / math.sqrt(gain)}
        print(f"{k:9s} {xs:10.4g} fb  acc {A:.4f} -> {B:.4f}  x{gain:.3f}+-{err:.3f}  events {xs * A * LUMI:10.4g} -> {xs * B * LUMI:10.4g}  "
              f"stat. error x{1 / math.sqrt(gain):.3f}")
    c = lambda t: (math.cos(math.radians(t)) + math.cos(math.radians(t)) ** 3 / 3) * 0.75
    out["schannel"] = {"label": "pair production at 10 TeV (1 + cos$^2$)", "group": "direct", "acc10": c(10), "acc6": c(deg), "gain": c(deg) / c(10)}
    print("s-channel pairs, 1 + cos^2:", round(c(10), 4), "->", round(c(deg), 4), f"x{c(deg) / c(10):.3f}")
    (HERE / "results" / ("acceptance.json" if deg == 6 else f"acceptance_{deg:g}deg.json")).write_text(json.dumps(out, indent=1))
    return out


def fig(png):
    import standard_figs as sf
    plt, d = sf.plt, json.loads((HERE / "results" / "acceptance.json").read_text())
    INK, GREY, BLUE = sf.INK, sf.GREY, "#4c72b0"

    # acceptance at 10 and at 6 degrees, one line per channel
    ks = [k for k in d if d[k]["group"] not in ("muon",)]
    ks.sort(key=lambda k: d[k]["gain"])
    f, ax = plt.subplots(figsize=(6.0, 0.3 * len(ks) + 0.7))
    for i, k in enumerate(ks):
        a, b = 100 * d[k]["acc10"], 100 * d[k]["acc6"]
        ax.plot([a, b], [i, i], color=GREY, lw=0.8, zorder=1)
        ax.plot(a, i, "o", ms=4, color=GREY)
        ax.plot(b, i, "o", ms=4, color=BLUE)
        ax.text(b + 1.2, i, f"+{100 * (d[k]['gain'] - 1):.0f}%" if d[k]["gain"] > 1.095 else f"+{100 * (d[k]['gain'] - 1):.1f}%", color=BLUE, fontsize=9, va="center")
    ax.set_yticks(range(len(ks)), [d[k]["label"] for k in ks])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    i = len(ks) - 1
    ax.text(100 * d[ks[i]]["acc10"], i + 0.35, r"10$^\circ$", color=GREY, ha="center", fontsize=9)
    ax.text(100 * d[ks[i]]["acc6"], i + 0.35, r"6$^\circ$", color=BLUE, ha="center", fontsize=9)
    ax.set_xlabel("events with every decay product in the main detector [%]")
    ax.set_ylim(-0.6, len(ks) - 0.1)
    f.savefig(Path(png) / "acceptance_gain.png", dpi=220)
    f.savefig(sf.OUT / "acceptance_gain.pdf")
    plt.close(f)

    # where the muons of VBF go
    ch = channels()
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    e, _ = eta_pt(np.stack([np.load(NPZ)["mmh"][:, i, 1:] for i in range(3) if abs(np.load(NPZ)["mmh"][0, i, 0]) == 13], 1))
    bins = np.arange(0, 8.01, 0.15)
    for v, lab, c, x in ((ch["wz_1"][3], "WZ", GREY, 1.7), (e.ravel(), "ZZ to H", INK, 5.7)):
        h = 100 * np.histogram(v, bins)[0] / len(v) / 0.15
        ax.stairs(h, bins, color=c, lw=1)
        ax.text(x, np.interp(x, bins[:-1] + 0.075, h) + 2, lab, color=c, fontsize=9.5, ha="center" if c == GREY else "left")
    t = ax.get_ylim()[1]
    ax.axvspan(ETA["10"], ETA["6"], color=BLUE, alpha=0.18, lw=0)
    ax.text(ETA["10"] - 0.08, t, r"10$^\circ$", ha="right", va="top", fontsize=9.5)
    ax.text(ETA["6"] + 0.08, t, r"6$^\circ$", color=BLUE, va="top", fontsize=9.5)
    ax.set_xlabel(r"$|\eta|$ of the scattered muon")
    ax.set_ylabel(r"% of muons per unit $|\eta|$")
    f.savefig(Path(png) / "vbf_central_muons.png", dpi=220)
    f.savefig(sf.OUT / "vbf_central_muons.pdf")
    plt.close(f)


if __name__ == "__main__":
    {"import": lambda: import_(sys.argv[2]), "table": lambda: table(*map(float, sys.argv[2:3])), "fig": lambda: fig(sys.argv[2])}[sys.argv[1]]()
