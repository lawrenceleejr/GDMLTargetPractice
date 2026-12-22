"""The fan that crosses the IP, and three bores against it (one figure per bore).

    python3 shadow_fig.py rays.npz       # rays: r(z) of every stage-A particle, field on
"""
import json
import sys

import numpy as np

import standard_figs as sf                     # style, helpers
from standard_figs import plt, LogNorm
import mass
import nozzle as nzm
import shadow as sh
import shape

D = np.load(sys.argv[1])
R, Z, KE = D["r"] / 10, D["z"] / 10, D["ke"] / 1e3          # cm, cm, GeV
BINS = np.linspace(0, 6, 121)
E = mass.e030().bore() + [(100.1, 0.3003), (200.0, nzm.stay_clear(200))]
K = [(6.0, 1.0), (15.0, 0.6), (100.0, 0.3), (200.0, nzm.stay_clear(200))]
HITS = {}
for tag, name, bore, tip in (("k4geo", "k4geo", K, None), ("e030", "e030 (earlier optimum)", E, None),
                             ("shadow", "shadowed bore, waist at 1 m", sh.DESIGNS["shadow100"].points, 1),
                             ("trap", "shadowed bore + trap", sh.DESIGNS["trap100"].points, 1)):
    a = np.abs(Z)
    b = np.interp(a, [p[0] for p in bore], [p[1] for p in bore])
    b[a < bore[0][0]] = 2.3
    h = R >= b[None, :]
    first = np.where(h.any(1), h.argmax(1), len(Z))
    alive = np.arange(len(Z))[None, :] < first[:, None]
    H = np.array([np.histogram(R[alive[:, i], i], BINS, weights=KE[alive[:, i]])[0] for i in range(len(Z))]).T / 2000
    zf = np.where(first < len(Z), Z[np.minimum(first, len(Z) - 1)], 999)
    thin = KE[(zf > 0) & (zf < 75)].sum() / 2000 * 1e3
    deep = KE[(zf >= 75) & (zf < 200)].sum() / 2000 * 1e3
    HITS[tag] = {"MeV_per_decay_on_downstream_tip_0_75cm": thin, "MeV_per_decay_75_200cm": deep}
    print(tag, HITS[tag])
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    dA = np.pi * np.diff(BINS ** 2)[:, None]
    ax.pcolormesh(Z, 0.5 * (BINS[1:] + BINS[:-1]), np.ma.masked_less_equal(H / dA, 0), cmap="Greys",
                  norm=LogNorm(1e-6, 1e2), shading="nearest", rasterized=True)
    for s in (1, -1):
        zz = np.linspace(bore[0][0], 150, 1500)
        inner = np.interp(zz, [p[0] for p in bore], [p[1] for p in bore])
        ax.fill_between(s * zz, inner, np.minimum([shape.r_out(z) if z <= 100 else 99 for z in zz], 6),
                        color="#c9d6e8", lw=0)
        ax.plot(s * zz, inner, color="#4c72b0", lw=0.6)
    ax.set(xlim=(-150, 150), ylim=(0, 6), xlabel="z [cm]   (beam travels to the right, collisions at 0)", ylabel="r [cm]")
    ax.set_title(f"{name}: {thin:,.1f} MeV per decay strikes the thin part of the far tip (0 to 75 cm)", fontsize=9.5, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    sf.save_pdf(fig, sf.OUT / f"shadow_fan_{tag}")
    plt.close(fig)
(sh.r2.HERE / "results" / "shadow_fan.json").write_text(json.dumps(HITS, indent=1))
