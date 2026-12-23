"""Where the leak is made: the ancestry of every tracker and ECAL hit.

g4sim's /analysis/lineage keeps the whole step history of each particle that
enters the detector and of all its ancestors. Weighted with the hit it makes,
that history gives two maps of the tip, r against z:

  stream   hits per cm of vacuum or tungsten their ancestors flew through:
           bright vacuum is where new tungsten would stand in the way
  birth    where the photon that finally escapes was made or last scattered:
           bright tungsten is what radiates into the detector

Physics: std = FTFP_BERT, hp = FTFP_BERT_HP with everything stopped T_LATE after
the crossing (too late to be a prompt hit), hpall = HP to the end.

    python3 hotspots.py run std b024 [k4geo ...]     # four cores per shape
    python3 hotspots.py full std b024                # the same without staging, from 6 m
    python3 hotspots.py reduce std b024              # hits.pkl, maps.npz
    python3 hotspots.py table                        # standard against HP

"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import collimate as col
import occupancy as occ
import staged

IMAGE = "gdmltp-nozzle:lineage"
OUT = col.r2.WORK / f"hotspots{col.TAG}"
T_IP = json.loads((col.r2.SRC / "source.json").read_text())["t_bunch_at_ip_ns"]
T_LATE = 10.0         # ns; a prompt hit leaves the tip (R < 1.02 m) within 1 ns of 3.4 ns
PHYS = {"std": {},
        "hp": {"physics_list": "FTFP_BERT_HP", "kill_after_ns": round(T_IP + T_LATE)},
        "hpall": {"physics_list": "FTFP_BERT_HP"}}
LINEAGE = {"lineage": "lineage.csv", "lineage_pdg": [22, 11, -11], "lineage_max_ns": round(T_IP + T_LATE)}


def run(phys, names, jobs=4, lineage=True, bores=None):
    os.environ["GDMLTP_IMAGE_GEANT4"] = IMAGE
    staged.STAGEA = col.STAGE
    staged.split_tipzone(jobs)
    staged.EXTRA = {**PHYS[phys], **(LINEAGE if lineage else {})}
    for n in names:
        b = (bores or {}).get(n) or col.design(n)
        staged.evaluate_tip(b, OUT / phys / n, n_chunks=jobs, jobs=jobs)


def run_full(phys, names, jobs=4):
    """The whole nozzle without staging: ancestry from the source at 6 m.
    work/hotspots_full/<physics>/<name>; also a full check of the shape."""
    import evaluate as ev
    import layers as L
    import winner
    os.environ["GDMLTP_IMAGE_GEANT4"] = IMAGE
    ch, _, _ = L.chunks()
    x = {**LINEAGE, "lineage_max_ns": round(T_IP + 50), **PHYS[phys]}
    pl = x.pop("physics_list", None)
    if "kill_after_ns" in x:
        x["kill_after_ns"] = round(T_IP + 50)       # prompt hits leave as far out as 6 m
    for n in names:
        nz = winner.BoreNozzle.__new__(winner.BoreNozzle)
        nz.name, nz.bore = n, design(n)
        ev.evaluate(nz.validate(), ch, Path(f"{OUT}_full") / phys / n, jobs=jobs, physics_list=pl,
                    mesh=False, extra=x)


def ratios(recs, keys=col.KEYS):
    """{name: record}, the first being the reference -> ratios with paired errors."""
    n = int(np.load(col.STAGE / "fixed.npz")["n_events"])
    tb = occ.bunch_times(col.r2.SRC / "source.hepmc")
    pe = {k: col.shadow.score(r, tb, n) for k, r in recs.items()}
    ref = pe[next(iter(pe))]
    boot = np.random.default_rng(3).integers(0, n, (400, n))
    return {k: {q: (float(p[q].sum()), float(p[q].sum() / ref[q].sum()),
                    float((p[q][boot].sum(1) / ref[q][boot].sum(1)).std())) for q in keys} for k, p in pe.items()}


def table():
    rec = lambda d: dict(np.load(d / "result.npz", allow_pickle=True))
    for name in sorted({d.parent.name for d in OUT.glob("*/*/result.npz")}):
        r = {p: rec(OUT / p / name) for p in PHYS if (OUT / p / name / "result.npz").exists()}
        print(name)
        for p, row in ratios(r).items():
            print(f"  {p:6s}" + "".join(f"{q}: {v[0]:9.1f} ({v[1]:.3f}+-{v[2]:.3f})  " for q, v in row.items()))


# ------------------------------------------------------------- the ancestry
def leaks(d):
    """All traced crossings with their hit weights (tracker, ECAL), events numbered globally."""
    out, dirs = [], None
    if "pool" in Path(d).parts:                  # pool.py: pool electrons count scale times
        import pool
        ps = pool.pieces()
        dirs, idx = [p[0] for p in ps], [np.asarray(p[2]) + (10 ** 6 if p[0][0] == "p" else 0) for p in ps]
        scale = pool.score(d)["scale"]
    elif "_full" in str(d):
        import layers as L
        idx = [np.arange(first, first + n) for _, first, n in L.chunks()[0]]
    else:
        staged.STAGEA = col.r2.STAGEA if "_2m" in str(d) else col.STAGE
        idx = [i for _, i in staged.split_tipzone(len(list(Path(d).glob("c*"))))]
    for k, ii in enumerate(idx):
        c = dirs[k] if dirs else f"c{k}"
        q = pd.read_csv(Path(d) / c / "run" / "lineage_leaks.csv")
        if not len(q):
            continue
        q["chunk"], q["source_event"] = c, ii[q.event.to_numpy()]
        if dirs and c[0] == "p":
            q["weight"] *= scale
        out.append(q)
    q = pd.concat(out, ignore_index=True)
    rec = {f"cx_{a}": q[b].to_numpy() for a, b in dict(pdg="pdg", ke="ke_MeV", x="x_mm", y="y_mm", z="z_mm",
                                                       px="px", py="py", pz="pz", t="t_ns").items()}
    rec["cx_event"] = np.arange(len(q))          # one "event" per crossing: weights come back per crossing
    pe = occ.per_event(rec, np.full(len(q), T_IP), len(q))
    w = q.weight.to_numpy() if "weight" in q else 1.0      # roulette (boost.py)
    q["trk"], q["ecal"] = pe["trk_total"] * w, pe["ecal_n"] * w
    return q[(q.trk > 0) | (q.ecal > 0)].reset_index(drop=True)


def steps(d):
    """The ancestors' polylines, one row per step, all chunks."""
    out = []
    for k in range(len(list(Path(d).glob("c*")))):
        s = pd.read_csv(Path(d) / f"c{k}" / "run" / "lineage.csv", dtype={"creator": "category", "process": "category"})
        s["chunk"] = k
        out.append(s)
    return pd.concat(out, ignore_index=True)


def histories(d):
    """One entry per hit: its weights and the path that led to it, from the
    particle that came in at 1 m to the crossing: points [n, 4] (x, y, z in cm,
    kinetic energy after the point), pdg of each segment, and where each
    generation starts."""
    q = leaks(d)
    for k, lk in q.groupby("chunk"):
        s = pd.read_csv(Path(d) / k / "run" / "lineage.csv")
        P = s[["x_mm", "y_mm", "z_mm", "ke_MeV"]].to_numpy() / [10, 10, 10, 1]
        key = s.event.to_numpy() * 10 ** 9 + s.track.to_numpy()
        first = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]
        at = {key[a]: (a, b) for a, b in zip(first[:-1], first[1:])}
        parent, pdg, creator = s.parent.to_numpy(), s.pdg.to_numpy(), s.creator.to_numpy()
        for r in lk.itertuples():
            tid, end, seg = r.track, None, []
            while True:
                a, b = at[r.event * 10 ** 9 + tid]
                if end is not None:       # follow the parent only as far as this child's birth
                    b = a + 1 + int(np.argmin(((P[a:b, :3] - end) ** 2).sum(1)))
                seg.append((P[a:b], pdg[a], creator[a]))
                end, tid = P[a, :3], parent[a]
                if tid == 0:
                    break
            seg.reverse()
            yield r, np.concatenate([x[0] for x in seg]), \
                np.concatenate([np.full(len(x[0]), x[1]) for x in seg]), \
                np.cumsum([0] + [len(x[0]) for x in seg[:-1]]), [x[2] for x in seg]


def in_tungsten(points, x, y, z):
    az, r = np.abs(z), np.hypot(x, y)
    if points[-1][0] <= 100:
        points = [*points, (100.01, 0.3), (595.0, col.K4.r_bore(595.0))]
    zz, rr = np.array(points).T
    grid = np.linspace(0, 595, 2381)
    out = np.interp(az, grid, [min(col.shape.r_out(max(v, 6), col.CONE), col.K4.r_out(max(v, 6))) for v in grid])
    return (az >= zz[0]) & (az <= 595) & (r >= np.interp(az, zz, rr)) & (r <= out)


DZ, DR = 1.0, 0.1        # cm
NR = 180                 # r 0..18


def design(name):
    import features
    import waist
    return col.Bore(waist.W[name], name) if name in waist.W and name not in ("b024", "k4geo") else features.shape(name)


def reduce(phys, name, points=None):
    """hits[name]_*.npz: per hit the route, and the maps summed over hits."""
    d = Path(name) if "/" in name else OUT / phys / name
    name, ZM = d.name, 600 if "_full" in str(d) else 200 if "_2m" in str(d) else 100
    NZ = 2 * ZM
    points = points or design(name).points
    maps = {f"{m}_{w}": np.zeros((NR, NZ)) for m in ("stream", "birth", "entry") for w in ("trk", "ecal")}
    rows = []
    for r, P, pdg, gen, creators in histories(d):
        a, b = P[:-1, :3], P[1:, :3]
        L = np.linalg.norm(b - a, axis=1)
        m = np.maximum(1, np.ceil(L / 0.05)).astype(int)       # samples every 0.5 mm
        i = np.repeat(np.arange(len(L)), m)
        f = (np.arange(len(i)) - np.repeat(np.cumsum(m) - m, m) + 0.5) / m[i]
        X = a[i] + (b - a)[i] * f[:, None]
        w = in_tungsten(points, *X.T)
        cz, cr = np.floor(X[:, 2] / DZ).astype(int) + NZ // 2, np.floor(np.hypot(X[:, 0], X[:, 1]) / DR).astype(int)
        ok = (cz >= 0) & (cz < NZ) & (cr < NR)
        cell = np.unique(cr[ok] * NZ + cz[ok])                  # each hit counts once per cell
        # last generation: where it was made, or last changed direction or energy inside tungsten
        last = P[gen[-1]:]
        u = np.diff(last[:, :3], axis=0)
        n = np.linalg.norm(u, axis=1)
        u = u / np.maximum(n, 1e-12)[:, None]
        turn = [0] + [j + 1 for j in range(len(u) - 1) if n[j] > 1e-6 and n[j + 1] > 1e-6 and u[j] @ u[j + 1] < 1 - 1e-5] \
            if abs(r.pdg) == 22 else [0]
        src = last[turn[-1]]
        ent = X[np.argmax(w)] if w.any() else np.full(3, np.nan)
        for wt, tag in ((r.trk, "trk"), (r.ecal, "ecal")):
            if wt:
                maps[f"stream_{tag}"].flat[cell] += wt
                for v, key in ((src, "birth"), (ent, "entry")):
                    if np.isfinite(v[2]) and abs(v[2]) < ZM:
                        jr = int(np.hypot(v[0], v[1]) / DR)
                        if jr < NR:
                            maps[f"{key}_{tag}"][jr, int(v[2] // DZ) + NZ // 2] += wt
        # tungsten crossed by the final flight, and by the whole path
        tail = i >= gen[-1] + turn[-1]
        rows.append((r.source_event, r.pdg, r.trk, r.ecal, r.ke_MeV, r.x_mm / 10, r.y_mm / 10, r.z_mm / 10,
                     *src[:3], *ent, *P[0, :3], P[0, 3], pdg[0], float((L[i] / m[i])[w & tail].sum()),
                     float((L[i] / m[i])[w].sum()), len(gen), creators[-1], bool((np.abs(pdg) == 2112).any())))
    q = pd.DataFrame(rows, columns="event pdg trk ecal ke x y z bx by bz ex ey ez ix iy iz ike ipdg w_last w_all "
                                   "generations creator via_neutron".split())
    q.to_pickle(d / "hits.pkl")
    np.savez_compressed(d / "maps.npz", **maps)
    print(phys, name, len(q), "hits traced")
    return q, maps


def where(phys, names):
    """Share of the hits (percent of b024's or the first shape's total) by the
    first tungsten their ancestry touches and by where the escaping particle was made."""
    ref = None
    zone = lambda z, lab: np.select([z < -99.9, z < -66.2, z < -65.8, z < -41, z < -12, z < 12, z < 24, z < 40.9, z < 41.2, z < 66], lab, "")
    A = ["waist", "ring/pocket", "rim", "neck in", "near front", "", "far lip", "far front", "far face", "far neck"]
    for n in names:
        d = OUT / phys / n
        q = pd.read_pickle(d / "hits.pkl") if (d / "hits.pkl").exists() else reduce(phys, n)[0]
        t = q[["trk", "ecal"]].sum()
        ref = t if ref is None else ref
        print(f"{n}: trk {t.trk:.1f} ecal {t.ecal:.0f}   (% of {names[0]})")
        for c, lab in (("ez", "first contact"), ("bz", "made at")):
            g = 100 * q.groupby(zone(q[c].to_numpy(), A))[["trk", "ecal"]].sum() / ref
            print(f"  {lab:14s}" + "  ".join(f"{k or 'pipe/deep'} {v.trk:.0f}/{v.ecal:.0f}" for k, v in g.iterrows()))


def routes(names, phys="std"):
    """route() for pool.py's shapes, with the waist where each shape has it."""
    import waist
    for n in names:
        z = -min(z for z, r in waist.W[n] if z > 75 and r < 0.75)      # downstream end of the first ring
        print(f"--- {n} (waist ends at {z:g} cm)")
        route(OUT.parent / "pool" / phys / n, z)


def route(d, z_waist=-100.0):
    """Per hit: the last scatter or birth before its ancestry passes the 3 mm
    waist (z, r above the 5 sigma line, energy, angle), nan if it never comes
    from beyond; from a full run, work/hotspots_full. Saved as route.pkl."""
    rows = []
    for r, P, pdg, gen, _ in histories(d):
        up = np.flatnonzero(P[:, 2] < z_waist)
        row = [r.source_event, r.trk, r.ecal] + [np.nan] * 5
        if len(up) and up[-1] < len(P) - 1:              # else it left through the far cone's side
            j = up[-1]                                   # last point beyond the waist
            u = np.diff(P[:j + 2, :3], axis=0)
            n = np.linalg.norm(u, axis=1)
            while j > 0 and j not in gen and n[j - 1] > 1e-7 and n[j] > 1e-7 \
                    and u[j - 1] @ u[j] / (n[j - 1] * n[j]) > 1 - 1e-12 and P[j, 3] > (1 - 1e-6) * P[j - 1, 3]:
                j -= 1                                   # only a boundary, not an interaction
            x, y, z, ke = P[j]
            row[3:] = [z, np.hypot(x, y) - col.shadow.nzm.stay_clear(-z), ke, 1e3 * np.arccos(np.clip(u[j, 2] / max(n[j], 1e-12), -1, 1)),
                       abs(pdg[j])]
        rows.append(row)
    q = pd.DataFrame(rows, columns="event trk ecal z above ke mrad pdg".split())
    q.to_pickle(Path(d) / "route.pkl")
    T = q[["trk", "ecal"]].sum()
    print(f"{len(q)} hits from {q.event.nunique()} decays: trk {T.trk:.1f}, ecal {T.ecal:.0f}; percent by last interaction beyond the waist")
    for c, b in (("z", [-600, -300, -200, -180, -150, -140, -130, -120, -115, -110, -105, -101, -100, -95, -90, -85]), ("above", [-1, 0.0005, 0.002, 0.02, 0.1, 1, 50]),
                 ("ke", [0, 1, 10, 100, 1e3, 1e4, 1e5, 1e7]), ("mrad", [0, 1, 3, 10, 30, 100, 4000])):
        g = (100 * q.groupby(pd.cut(q[c], b), observed=True)[["trk", "ecal"]].sum() / T).round(1)
        print(f"  {c:6s}" + "  ".join(f"{k.left:g}..{k.right:g}: {v.trk:.0f}/{v.ecal:.0f}" for k, v in g.iterrows()))
    print("  never beyond", (100 * q[q.z.isna()][["trk", "ecal"]].sum() / T).round(1).to_dict())
    return q


def figures(phys, name):
    """The routes of the hits on the bore (one simulation from 6 m, no staging):
    share of all hits whose ancestors flew through a point, with the place of
    their last scatter before the waist under it."""
    import standard_figs as sf
    plt = sf.plt
    from matplotlib.colors import LogNorm
    from scipy.ndimage import gaussian_filter
    d = OUT.parent / "hotspots_full" / phys / name
    if not (d / "maps.npz").exists():
        reduce(phys, str(d))
    m, q, w = np.load(d / "maps.npz"), pd.read_pickle(d / "hits.pkl"), pd.read_pickle(d / "route.pkl")
    a = 50 * (m["stream_trk"] / q.trk.sum() + m["stream_ecal"] / q.ecal.sum())
    NZ = a.shape[1]
    z = np.linspace(design(name).points[0][0], 600, 3000)
    bore = np.interp(z, *np.array([*design(name).points, (100.01, 0.3), (595.0, 1.78)]).T)
    f, ax = plt.subplots(figsize=(6.6, 2.9))
    g = gaussian_filter(a, (0.4, 0.7))
    for lo, hi in ((-200, 100),):
        ax.imshow(np.where(g > 0.3, g, np.nan), origin="lower", aspect="auto", extent=(-NZ / 2, NZ / 2, 0, NR * DR),
                  cmap="Greys", norm=LogNorm(0.5, 200), interpolation="nearest")
        for s in (-1, 1):
            ax.plot(s * z, bore, color="#b03a2e", lw=0.8)
        ax.set(xlim=(lo, hi), ylim=(0, 3), ylabel="radius [cm]")
    ax.text(-198, 2.75, "darker: more of the hits had an ancestor passing here", fontsize=8, color="0.3")
    ax.text(-197, 0.72, "bore wall", fontsize=8, color="#b03a2e")
    ax.text(-54, 0.98, "neck", fontsize=8, color="#b03a2e", ha="center")
    ax.annotate("3 mm waist", (-100, 0.3), (-100, 2.0), fontsize=8, color="#b03a2e", ha="center",
                arrowprops=dict(arrowstyle="-", color="#b03a2e", lw=0.5))
    ax.set_xlabel("z [cm]    (the beam comes from the left, the collision point is at 0)")
    ax.spines[["top", "right"]].set_visible(False)
    sf.save_pdf(f, sf.OUT / f"hot_route_{name}")
    plt.close(f)
    f, bx = plt.subplots(figsize=(6.6, 2.2))
    h = [np.histogram(w.z, np.arange(-200, -99.5, 1.0), weights=100 * w[k] / w[k].sum())[0] for k in ("trk", "ecal")]
    bx.vlines(np.arange(-199.5, -100, 1.0), 0, (h[0] + h[1]) / 2, color="0.25", lw=1.4)
    last = float((h[0][-1] + h[1][-1]) / 2)
    bx.annotate(f"{last:.0f}% scatter last in the final centimetre", (-100, last), (-96, last * 0.93), fontsize=8, color="0.25", va="top")
    bx.set(xlabel="z of the last scatter before the 3 mm waist at -100 cm [cm]", ylabel="% of hits per cm", xlim=(-200, -62), ylim=(0, None))
    bx.set_xticks([-200, -175, -150, -125, -100])
    bx.spines[["top", "right"]].set_visible(False)
    sf.save_pdf(f, sf.OUT / f"hot_lastscatter_{name}")
    plt.close(f)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    a = sys.argv[1:]
    {"run": lambda: run(a[1], a[2:]), "full": lambda: run_full(a[1], a[2:]), "table": table,
     "reduce": lambda: reduce(a[1], a[2]),
     "where": lambda: where(a[1], a[2:]),
     "routes": lambda: routes(a[1:]),
     "route": lambda: route(OUT.parent / a[1]),
     "fig": lambda: figures(a[1], a[2])}[a[0]]()
