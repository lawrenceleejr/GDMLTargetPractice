"""Where the hits left by a shape come from beyond 2 m, and what could be done about it.

Each hit is followed back to the particle that crossed |z| = 2 m, and that
particle's line back to the nozzle's end face at 5.95 m. Three groups:

  clear     electrons above 100 GeV that never touched anything (the pool)
  straight  other particles whose line runs through the bore from the end face:
            made in the magnets, or in the vacuum
  wall      particles that come off the bore wall between 2 and 6 m

Only the last group can be changed by reshaping the bore beyond 2 m.

    python3 outer.py origin s017 s022        # results/outer_origin.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import occupancy as occ
import pool as P

T = P.hs.T_IP
KEYS = P.KEYS
Z_END = 595.0


def back_line(x, y, z, px, py, pz, zs):
    """r [cm] of the particle's line at the planes zs [cm] of the side it came from."""
    f = (zs - z) / pz
    return np.hypot(x + px * f, y + py * f)


def rest_hits(d):
    """One row per hit of the rest sample (all showers), with its root at 2 m."""
    out = []
    dirs = [Path(d)] + sorted(Path(d).glob("rest[0-9]*"))
    ps = [p for p in P.pieces() if p[0][0] == "r"]
    dirs = [x for x in dirs if all((x / t / "finished").exists() for t, _, _ in ps)]
    src = {t: [e["particles"] for e in P.read_events(f)] for t, f, _ in ps}
    for x in dirs:
        for t, _, ids in ps:
            q = pd.read_csv(x / t / "run" / "lineage_leaks.csv")
            if not len(q):
                continue
            h = occ.hits({f"cx_{a}": q[b].to_numpy() for a, b in P.boost.FIELDS.items()}, T)
            for k in KEYS:
                q[k] = h[k] * q.weight / len(dirs)
            q = q[(q.trk_total > 0) | (q.ecal_n > 0)]
            if not len(q):
                continue
            s = pd.read_csv(x / t / "run" / "lineage.csv", usecols=["event", "track", "parent"]).drop_duplicates()
            up = {(a, b): c for a, b, c in s.itertuples(index=False)}
            root = []
            for a, b in zip(q.event, q.track):
                while up.get((a, b), 0) > 0:
                    b = up[(a, b)]
                root.append(b)
            q["root"], q["piece"], q["decay"] = root, t, ids[q.event.to_numpy()]
            out.append(q)
    return pd.concat(out, ignore_index=True), src


def group(p):
    """'straight' or the place on the wall [cm] the line comes from."""
    sgn = -1 if p["pz"] > 0 else 1                       # which side it came in from
    zs = np.linspace(abs(p["z"]) / 10, Z_END, 800)
    r = back_line(p["x"] / 10, p["y"] / 10, p["z"] / 10, p["px"], p["py"], p["pz"], sgn * zs)
    out = r > np.array([P.r2.K4.r_bore(max(z, 100.0)) for z in zs]) + 0.005
    return "straight" if not out.any() else float(zs[np.argmax(out)])


def origin(names):
    res = {}
    for n in names:
        d = P.OUT / "std" / n
        pe = P.score(d, 0)
        q, src = rest_hits(d)
        roots = [src[t][e][r - 1] for t, e, r in zip(q.piece, q.event, q.root)]
        g = [group(p) for p in roots]
        q["wall"] = [x != "straight" for x in g]
        q["zw"] = [np.nan if x == "straight" else x for x in g]
        q["kind"], q["e0"] = [p["pdg"] for p in roots], [p["e"] for p in roots]
        res[n] = {}
        for k in KEYS[:4:2] + KEYS[4:]:
            clear, st, wa = pe["scale"] * pe["p"][k].sum(), q[k][~q.wall].sum(), q[k][q.wall].sum()
            tot = clear + st + wa
            res[n][k] = {"hits": tot, "clear": clear / tot, "straight": st / tot, "wall": wa / tot}
            print(f"{n} {k:14s} {tot:6.1f}  clear {clear / tot:.2f}  straight {st / tot:.2f}  wall {wa / tot:.2f}"
                  f"  (rest by score() {pe['r'][k].sum():.1f}, here {st + wa:.1f})")
        for k in ("trk_total", "ecal_n"):
            for w in (False, True):
                a = q[q.wall == w]
                by = a.groupby(a.kind.abs())[k].sum()
                print("   ", k, "wall" if w else "straight", {int(i): round(v, 1) for i, v in by.items()},
                      "decays", a[a[k] > 0].decay.nunique(), "median E of the root [GeV]",
                      round(float(a[a[k] > 0].e0.median()) / 1e3, 2) if (a[k] > 0).any() else "-")
            a = q[q.wall]
            print("    on the wall at [cm]", np.histogram(a.zw, [200, 205, 250, 300, 400, 500, 595], weights=a[k])[0].round(1))
    (Path(P.r2.HERE) / "results" / "outer_origin.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"origin": origin}[sys.argv[1]](sys.argv[2:])
