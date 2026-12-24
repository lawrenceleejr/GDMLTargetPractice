"""Where the photons above 20 MeV leave the nozzles, when, and what they meet.

    python3 hard_photons.py k4geo s017_pipe 22tp_pipe     # results/hard_photons.json

Straight rays from the crossing record of the full simulation. A photon that meets
the tungsten again (the 10 degree cone of either nozzle, |z| <= 1 m; the parallel
sided part beyond has a radius of 17.6 cm growing to 55 cm at 5.95 m) before it reaches the
tracker or the ECAL never becomes a hit; it showers in the far nozzle instead.
"""
import json
import sys

import numpy as np

import nozzle as nzm
import occupancy as occ
import standard_figs as sf
import winner as W

K4 = nzm.Nozzle()


def fate(r, m, t, outer_cm=K4.r_out):
    """per photon: angle to the axis, delay, path to the ECAL blocked or not."""
    x, y, z = (r[k][m] for k in ("cx_x", "cx_y", "cx_z"))
    p = np.stack([r[k][m] for k in ("cx_px", "cx_py", "cx_pz")])
    u = p / np.linalg.norm(p, axis=0)
    s = np.linspace(1, 6000, 3000)
    X, Y, Z = (a[:, None] + b[:, None] * s for a, b in zip((x, y, z), u))
    R, Z = np.hypot(X, Y), np.abs(Z)
    zz = np.linspace(60, 5950, 600)
    outer = np.interp(Z, zz, [10 * outer_cm(q / 10) for q in zz], left=0, right=1e9)
    nozzle = (R < outer) & (Z >= 60)
    box = lambda b: (R >= b["rmin"]) & (R <= b["rmax"]) & (Z <= b["zmax"]) & (Z >= b.get("zmin", 0))
    first = lambda q: np.where(q.any(1), q.argmax(1), 10**9)
    n, e, k = first(nozzle), np.minimum(first(box(occ.ECAL_B)), first(box(occ.ECAL_E))), first(box(occ.TRK))
    dt = r["cx_t"][m] - t[r["cx_event"].astype(int)[m]] - np.sqrt(x * x + y * y + z * z) / occ.C_MM_NS
    return {"theta": np.degrees(np.arccos(np.abs(u[2]))), "dt": dt, "nozzle": n < e, "ecal": e < n, "trk": k < n,
            "z": z, "r": np.hypot(x, y), "toward": np.sign(u[2])}


if __name__ == "__main__":
    n_ev = sum(c[2] for c in W.L.chunks()[0])
    n = sf.n_decays_of(W.L.SRC, n_ev)                          # decays, not only those that send something
    t = W.occ.bunch_times(W.L.SRC / "source.hepmc", n_ev)
    out = {}
    for k in sys.argv[1:]:
        r = dict(np.load(W.RUNS / k / "result.npz", allow_pickle=True))
        m = (r["cx_pdg"] == 22) & (r["cx_ke"] > 20)
        import narrow
        slim = narrow.re.fullmatch(r"[cn][\d.]+\w*", k)
        f, e = fate(r, m, t, narrow.tip(k).outer if slim else K4.r_out), r["cx_ke"][m]
        on = np.abs(f["dt"]) <= 1
        ev = r["cx_event"].astype(int)[m]
        q = out[k] = {"per_decay": m.sum() / n, "meets the far nozzle first": f["nozzle"].sum() / n, "reaches the ECAL": f["ecal"].sum() / n,
                      "reaches the ECAL within 1 ns": (f["ecal"] & on).sum() / n, "GeV into the ECAL": e[f["ecal"]].sum() / n / 1e3,
                      "GeV into the far nozzle": e[f["nozzle"]].sum() / n / 1e3, "decays_ecal": len(np.unique(ev[f["ecal"]])),
                      "neither": (~f["ecal"] & ~f["nozzle"]).sum() / n}
        print(k, {a: round(float(b), 5) for a, b in q.items()})
        print("   median theta", np.median(f["theta"]).round(1), " z quantiles", np.percentile(f["z"], [5, 25, 50, 75, 95]).round(0),
              " r", np.percentile(f["r"], [5, 50, 95]).round(0), " E", np.percentile(e, [5, 50, 95]).round(0), " dt", np.percentile(f["dt"], [5, 50, 95]).round(2))
    (W.RES / "hard_photons.json").write_text(json.dumps(out, indent=1, default=float))
