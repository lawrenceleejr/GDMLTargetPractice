"""Standard figures for every simulated nozzle design (Tufte style, one panel
per PDF):

* **emerging spectra**: kinetic-energy spectra of the particles that enter
  the detector region, per decay, one figure per species with the designs
  overlaid (photons, neutrons, e+-), the tracker (15 keV in Si) and ECAL
  (0.5 MeV) thresholds marked;
* **energy-deposition map**: deposited energy density per decay in r-z
  (G4 scoring mesh, `evaluate.MESH`), the nozzle's outline drawn on it,
  one figure per design, full length and the |z| < 2.5 m region;
* **deposition ratio map** of a design to the reference (k4geo): where the
  energy moved.

    python3 standard_figs.py --tag hp --source work/source2 --events 500 \\
        k4geo=work/hp/k4geo e030=work/hp/e030 ...

Every full-simulation result (evaluate.evaluate) carries the spectra; the
maps need `edep_rz`, scored by default since the mesh was added.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
plt.style.use(str(HERE / "tufte.mplstyle"))
from tufte_helpers import save_pdf, spines_to_data_range  # noqa: E402

OUT = HERE / "figures"
INK, GREY = "#1f1f1f", "#777777"
PALETTE = ["#1f1f1f", "#4c72b0", "#c44e52", "#55a868", "#8172b2", "#937860", "#da8bc3"]
SPECIES = {"photon": ([22], "photons"), "neutron": ([2112], "neutrons"),
           "electron": ([11, -11], "electrons and positrons")}
THRESH = {"photon": [(0.015, "15 keV: Si hit"), (0.5, "0.5 MeV: ECAL")]}
EDGES = np.logspace(-9, 6, 76)          # MeV, 5 bins per decade


# --------------------------------------------------------------- spectra
def _tex(label):
    return label.replace("°", r"$^\circ$")


def spectrum(res, codes, n_decays):
    pdg = res["cx_pdg"].astype(int)
    m = np.isin(pdg, codes)
    h, _ = np.histogram(res["cx_ke"][m], EDGES)
    return h / n_decays / np.diff(np.log10(EDGES))          # dN/dlog10(E) per decay


def spectra(runs, n_decays, tag):
    """runs: [(label, result dict)], the first is the reference (drawn black)."""
    paths = []
    centres = np.sqrt(EDGES[1:] * EDGES[:-1])
    for key, (codes, title) in SPECIES.items():
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        hi, lo, xmin, xmax = 0.0, np.inf, np.inf, 0.0
        for i, (label, res) in enumerate(runs):
            y = spectrum(res, codes, n_decays)
            nz = np.nonzero(y)[0]
            if not len(nz):
                continue
            a, b = nz[0], nz[-1] + 1
            x, yy = EDGES[a:b + 1], y[a:b]
            col = PALETTE[i % len(PALETTE)]
            ax.stairs(yy, x, color=col, lw=1.0 if i else 0.8)
            # direct label, in the line's colour: a short column in the empty
            # upper-left corner (the curves overlap too much at their peaks)
            ax.text(0.02, 0.99 - 0.095 * i, _tex(label), transform=ax.transAxes,
                    color=col, fontsize=9.5, va="top")
            hi, lo = max(hi, yy.max()), min(lo, yy[yy > 0].min())
            xmin, xmax = min(xmin, x[0]), max(xmax, x[-1])
        if hi == 0:
            plt.close(fig)
            continue
        for e, lab in THRESH.get(key, []):
            ax.axvline(e, ymax=0.97 - 0.095 * len(runs), color=GREY, lw=0.4, ls=(0, (2, 2)))   # stops below the labels
            ax.annotate(lab, (e, max(lo, hi * 1e-6) / 1.5), xytext=(2, 2),
                        textcoords="offset points", color=GREY, fontsize=8.5,
                        rotation=90, va="bottom")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(max(lo, hi * 1e-6) / 1.5, hi * 2 * 6 ** max(len(runs) - 2, 0))
        ax.set_xlim(xmin, xmax * 3)
        ax.set_xlabel(f"kinetic energy of {title} entering the detector [MeV]")
        ax.set_ylabel("per decay, dN / dlog$_{10}$E")
        ax.minorticks_off()
        spines_to_data_range(ax)
        paths.append(save_pdf(fig, OUT / f"{tag}_spectrum_{key}"))
        plt.close(fig)
    return paths


# --------------------------------------------------------------- maps
def outline(gdml_path):
    """(r, z) closed outlines [cm] of the nozzle's parts; the beam pipe is not one of them, see pipe()."""
    text = Path(gdml_path).read_text()
    out = []
    for name, body in re.findall(r'<polycone name="([^"]+)"[^>]*>(.*?)</polycone>', text, re.S):
        if name.startswith(("Detector", "TipZone", "BlockSkin", "PipeCone")):
            continue
        pl = [(float(z), float(a), float(b)) for z, a, b in
              re.findall(r'z="([-\d.eE+]+)" rmin="([-\d.eE+]+)" rmax="([-\d.eE+]+)"', body)]
        z = [p[0] for p in pl] + [p[0] for p in reversed(pl)] + [pl[0][0]]
        r = [p[2] for p in pl] + [p[1] for p in reversed(pl)] + [pl[0][2]]
        out.append((np.array(z), np.array(r)))
    return out


def pipe(gdml_path):
    """(z, r) [cm] along the wall of the beryllium beam pipe, with the cones that close it in some designs."""
    text = Path(gdml_path).read_text()
    a, b, l = map(float, re.search(r'<tube name="BeamPipe_s" rmin="([^"]+)" rmax="([^"]+)" z="([^"]+)"', text.replace("\n", " ")).groups())
    p = [(l / 2, (a + b) / 2)]
    m = re.search(r'<polycone name="PipeCone_right[^"]*"[^>]*>(.*?)</polycone>', text, re.S)
    if m:
        p += [(abs(float(z)), (float(u) + float(v)) / 2) for z, u, v in re.findall(r'z="([-\d.eE+]+)" rmin="([-\d.eE+]+)" rmax="([-\d.eE+]+)"', m[1])]
    p = sorted(p)
    return np.array([-z for z, _ in reversed(p)] + [z for z, _ in p]), np.array([r for _, r in reversed(p)] + [r for _, r in p])


def density(res, n_decays):
    """Energy density per decay [MeV/cm^3] on the mesh, and its edges."""
    rz = res["edep_rz"]
    rmax, halfz = res["edep_rz_extent"]
    r = np.linspace(0, rmax, rz.shape[0] + 1)
    z = np.linspace(-halfz, halfz, rz.shape[1] + 1)
    vol = np.pi * np.diff(r ** 2)[:, None] * np.diff(z)[None, :]
    return rz / vol / n_decays, r, z


def _key(ax):
    """The colour key as an inset of the one panel, just right of the data."""
    return ax.inset_axes([1.01, 0.0, 0.018, 1.0])


def _safe(lab):
    return re.sub(r"[^A-Za-z0-9]+", "_", lab.replace("°", "deg")).strip("_")


def _map(ax, d, r, z, norm, cmap, outlines, zlim, rlim):
    ax.pcolormesh(z / 100, r, np.ma.masked_less_equal(d, 0) if isinstance(norm, LogNorm) else d,
                  norm=norm, cmap=cmap, shading="flat", rasterized=True)
    for zz, rr in outlines:
        ax.plot(zz / 100, rr, color="#6baed6", lw=0.35)
    ax.set_xlim(*zlim)
    ax.set_ylim(0, rlim)
    ax.set_xlabel(r"z [m]   (the beam enters from the left: upstream nozzle at z $<$ 0, downstream at z $>$ 0)")
    ax.set_ylabel("r [cm]")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def edep_maps(runs, n_decays, tag, gdmls):
    """One map per design (full length and |z| < 2.5 m), and ratio maps."""
    paths = []
    dens = {lab: density(res, n_decays) for lab, res in runs if "edep_rz" in res}
    if not dens:
        return paths
    vmax = max(d.max() for d, _, _ in dens.values())
    norm = LogNorm(vmin=vmax * 1e-8, vmax=vmax)
    for i, (lab, (d, r, z)) in enumerate(dens.items()):
        safe = _safe(lab)
        for view, zlim, rlim, size in (("full", (-6.2, 6.2), 60, (7.2, 2.6)),
                                       ("tip", (-2.5, 2.5), 30, (6.0, 2.8))):
            fig, ax = plt.subplots(figsize=size)
            _map(ax, d, r, z, norm, "magma_r", outline(gdmls[lab]), zlim, rlim)
            sm = plt.cm.ScalarMappable(norm=norm, cmap="magma_r")
            cb = fig.colorbar(sm, cax=_key(ax))
            cb.outline.set_visible(False)
            cb.ax.tick_params(width=0.4, length=2, labelsize=8)
            cb.set_label(r"deposited energy per decay [MeV/cm$^3$]", fontsize=8.5)
            ax.set_title(_tex(lab), fontsize=9.5, loc="left")
            paths.append(save_pdf(fig, OUT / f"{tag}_edep_{safe}_{view}"))
            plt.close(fig)
    ref_lab = next(iter(dens))
    d0 = dens[ref_lab][0]
    floor = d0.max() * 1e-6               # ignore cells with too little energy to compare
    for lab, (d, r, z) in list(dens.items())[1:]:
        safe = _safe(lab)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log10(np.where((d0 > floor) | (d > floor),
                                      np.maximum(d, floor) / np.maximum(d0, floor), np.nan))
        ratio = np.ma.masked_invalid(ratio)
        fig, ax = plt.subplots(figsize=(6.0, 2.8))
        nrm = TwoSlopeNorm(vcenter=0.0, vmin=-2.0, vmax=2.0)
        _map(ax, ratio, r, z, nrm, "RdBu_r", outline(gdmls[lab]), (-2.5, 2.5), 30)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=nrm, cmap="RdBu_r"), cax=_key(ax),
                          ticks=[-2, -1, 0, 1, 2])
        cb.ax.set_yticklabels(["1/100", "1/10", "1", "10", "100"], fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(width=0.4, length=2)
        cb.set_label(f"deposited energy relative to {ref_lab}", fontsize=8.5)
        ax.set_title(_tex(f"{lab} / {ref_lab}"), fontsize=9.5, loc="left")
        paths.append(save_pdf(fig, OUT / f"{tag}_edep_ratio_{safe}"))
        plt.close(fig)
    return paths


# --------------------------------------------------------------- driver
def make(runs_dirs, n_decays, tag):
    """runs_dirs: [(label, workdir with result.npz and c0/*.gdml)], reference first."""
    runs, gdmls = [], {}
    for lab, d in runs_dirs:
        d = Path(d)
        runs.append((lab, dict(np.load(d / "result.npz", allow_pickle=True))))
        g = sorted((d / "c0").glob("*.gdml"))
        gdmls[lab] = g[0] if g else None
    paths = spectra(runs, n_decays, tag)
    paths += edep_maps([(l, r) for l, r in runs if gdmls[l] is not None], n_decays, tag, gdmls)
    return paths


def n_decays_of(source_dir, n_events):
    meta = json.loads((Path(source_dir) / "source.json").read_text())
    return n_events * meta["n_decays"] / meta["n_events"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--source", required=True, help="source dir with source.json")
    ap.add_argument("--events", type=int, required=True)
    ap.add_argument("runs", nargs="+", help="label=workdir (reference first)")
    a = ap.parse_args()
    nd = n_decays_of(a.source, a.events)
    for p in make([tuple(s.split("=", 1)) for s in a.runs], nd, a.tag):
        print(p)
