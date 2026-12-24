"""Where the hits of a narrow nozzle come out, who makes them: python3 narrow_origin.py std c6 c5 c7"""
import sys
import numpy as np, pandas as pd
import boost, hotspots as hs, occupancy as occ, pool as P
phys = sys.argv[1]
for name in sys.argv[2:]:
    d, rows = P.OUT / phys / name, []
    n, npool = 0, len(np.load(P.OUT / "pool.npz")["e"])
    for tag, _, ids in P.pieces():
        q = pd.read_csv(d / tag / "run" / "lineage_leaks.csv")
        rec = {f"cx_{a}": q[b].to_numpy() for a, b in boost.FIELDS.items()}
        one = occ.hits(rec, hs.T_IP)
        w = q.weight.to_numpy() * (npool / P.N_POOL / P.FACTOR if tag[0] == "p" else 1)
        q = q.assign(trk=one["trk_total"] * w, ecal=one["ecal_n"] * w, hard=tag[0] == "p", ch=np.isin(np.abs(rec["cx_pdg"]), list(occ.CHARGED)))
        rows.append(q[(q.trk > 0) | (q.ecal > 0)])
    q = pd.concat(rows); T = q.trk.sum(); E = q.ecal.sum()
    print(f"{name}: tracker {T:.0f}, of it charged {q.trk[q.ch].sum() / T:.2f}, hard electrons {q.trk[q.hard].sum() / T:.2f};  ECAL {E:.0f}")
    b = [-600, -200, -150, -110, -75, -62, -44, -30, 0, 30, 44, 62, 75, 110, 150, 200, 600]
    for lab, c in (("tracker", "trk"), ("ECAL", "ecal")):
        h = np.histogram(q.z_mm / 10, b, weights=q[c])[0] / q[c].sum()
        print("  " + lab, "  ".join(f"{b[i]}..{b[i + 1]}:{v:.2f}" for i, v in enumerate(h) if v > .015))
    c = q[q.ch]; print("  charged: median KE", round(np.median(c.ke_MeV), 1), "MeV; r_exit", np.percentile(np.hypot(c.x_mm, c.y_mm), [10, 50, 90]).round(0), " largest single weight share", round(float(q.trk.max() / T), 3))
