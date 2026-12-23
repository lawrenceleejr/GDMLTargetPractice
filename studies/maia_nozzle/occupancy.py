"""Tracker and ECAL occupancy proxies for what the nozzle radiates.

Counting every particle that enters the detector region over-weights what
the detector never sees. This scores each leaked particle by its chance to
make a hit, using the MAIA_v0 envelopes from k4geo
(MuColl/MAIA/compact/MAIA_v0/MAIA_v0.xml):

* PROMPT only: arrival within [T_MIN, T_MAX] ns of the bunch crossing, after
  removing the time of flight from the IP (default -1 .. +1 ns). Slow
  neutrons and late capture gammas fall outside any readout window.
* TRACKER, hits per silicon layer crossed (r 30-1500 mm, |z| <= 2306 mm):
  - a charged particle (e+-, mu, pi, p) above CH_MIN_KE counts 1 if its
    helix in the 5 T solenoid can reach the tracker: start radius + 2 x curl
    radius >= 30 mm (r_c = p_T / 0.3 B). A 2 MeV electron curls at 1.3 mm,
    so most of what leaves through the beam pipe at r = 24 mm spirals along
    it and never reaches the first vertex layer. Loopers that cross several
    layers are not multiplied;
  - a photon whose straight line passes through the tracker volume counts
    its probability to interact in one layer, 1 - exp(-mu_Si(E) rho t),
    t = SI_T (300 um), and only if it can free charge above threshold: the
    largest deposit it can make (photoabsorption below 60 keV, else the
    Compton edge 2E^2/(m_e+2E)) must exceed SI_THR (default 15 keV, ~4000
    electron-hole pairs). Photons below that make no hit and do not count.
  - neutrons: not counted (no prompt silicon hits worth the name).
* ECAL (barrel r 1857-2124.5 mm |z| <= 2307; endcaps r 310-2124.5 mm,
  2307 <= |z| <= 2574.5): prompt photons whose straight line reaches it,
  above ECAL_MIN (default 0.5 MeV): their number and their energy.

    python3 occupancy.py fresh          # rescore the full-simulation runs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from hepmc_io import read_events  # noqa: E402

WORK = HERE / "work"
C_MM_NS = 299.792458
M_E = 0.51099895

T_MIN, T_MAX = -1.0, 1.0
CH_MIN_KE = 0.1          # MeV
B_TESLA = 5.0
SI_THR = 0.015           # MeV deposit
SI_T = 0.03              # cm
RHO_SI = 2.33
ECAL_MIN = 0.5           # MeV

# NIST XCOM total attenuation (with coherent) for silicon, cm2/g
_E = np.array([0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
               0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0])
_MU = np.array([33.89, 10.34, 4.464, 1.436, 0.7012, 0.4385, 0.3207, 0.2228, 0.1835, 0.1448,
                0.1275, 0.1082, 0.09614, 0.08748, 0.08077, 0.07082, 0.06361, 0.05688, 0.05183,
                0.04480, 0.03678, 0.03240, 0.02967, 0.02788, 0.02574, 0.02462, 0.02352, 0.02339])

TRK = dict(rmin=30.0, rmax=1500.0, zmax=2306.0)
ECAL_B = dict(rmin=1857.0, rmax=2124.5, zmax=2307.0)
ECAL_E = dict(rmin=310.0, rmax=2124.5, zmin=2307.0, zmax=2574.5)
CHARGED = {11, 13, 211, 321, 2212}


def mu_si(e):
    return np.exp(np.interp(np.log(np.clip(e, _E[0], _E[-1])), np.log(_E), np.log(_MU)))


def max_deposit(e):
    compton = 2 * e * e / (M_E + 2 * e)
    return np.where(e < 0.06, e, compton)


def photon_hit_prob(e):
    p = 1 - np.exp(-mu_si(e) * RHO_SI * SI_T)
    return np.where(max_deposit(e) >= SI_THR, p, 0.0)


def _reaches(x, y, z, px, py, pz, box, steps=400, length=6000.0, block=20000):
    """Does the straight ray from (x, y, z) along p pass through the box?
    Sampled at `steps` points; done in blocks so memory stays ~100 MB even
    for the millions of particles a closed-bore candidate leaks."""
    out = np.zeros(len(x), bool)
    s = np.linspace(0, length, steps)[None, :]
    for a in range(0, len(x), block):
        b = slice(a, a + block)
        p = np.sqrt(px[b] ** 2 + py[b] ** 2 + pz[b] ** 2)
        p = np.where(p > 0, p, 1.0)
        X = x[b, None] + (px[b] / p)[:, None] * s
        Y = y[b, None] + (py[b] / p)[:, None] * s
        Z = np.abs(z[b, None] + (pz[b] / p)[:, None] * s)
        R = np.sqrt(X * X + Y * Y)
        inside = (R >= box["rmin"]) & (R <= box["rmax"]) & (Z <= box["zmax"])
        if "zmin" in box:
            inside &= Z >= box["zmin"]
        out[b] = inside.any(axis=1)
    return out


def bunch_times(source, n_events=None, first=0):
    """When the bunch crosses the IP, per event in split_source order [ns]."""
    events = list(read_events(source))
    meta = Path(source).with_name("source.json")
    t_ip = json.loads(meta.read_text()).get("t_bunch_at_ip_ns") if meta.exists() else None
    if t_ip is not None:                    # ir_source.py: one clock for all events
        n = len(events) - first
        return np.full(min(n, n_events) if n_events else n, t_ip)
    order = np.random.default_rng(11).permutation(len(events))
    events = [events[i] for i in order][first:]
    if n_events:
        events = events[:n_events]
    t = np.empty(len(events))
    for i, e in enumerate(events):
        ps = e["particles"]
        t[i] = (-ps[0]["z"] / C_MM_NS) if e["attrs"].get("origin") == "drift" \
            else min(p["t"] for p in ps) + 6000.0 / C_MM_NS
    return t


def from_leak_files(run_dir, chunks):
    """Crossing record (with momenta) re-read from a full run's leak files."""
    cx = {k: [] for k in ("event", "pdg", "ke", "x", "y", "z", "px", "py", "pz", "t")}
    for k, (_, first, n) in enumerate(chunks):
        for e in read_events(Path(run_dir) / f"c{k}" / "run" / "leak.hepmc"):
            for p in e["particles"]:
                if abs(p["pdg"]) in (12, 14, 16):
                    continue
                cx["event"].append(first + e["number"])
                cx["pdg"].append(p["pdg"])
                cx["ke"].append(p["e"] - p["m"])
                for c in ("x", "y", "z", "px", "py", "pz", "t"):
                    cx[c].append(p[c])
    return {f"cx_{k}": np.array(v) for k, v in cx.items()}


def per_event(rec, tbx, n_events):
    """Per-event occupancy proxies (arrays of length n_events)."""
    ev_ = rec["cx_event"].astype(int)
    pdg = np.abs(rec["cx_pdg"].astype(int))
    ke = rec["cx_ke"]
    x, y, z = rec["cx_x"], rec["cx_y"], rec["cx_z"]
    px, py, pz = rec["cx_px"], rec["cx_py"], rec["cx_pz"]
    R = np.sqrt(x * x + y * y + z * z)
    dt = rec["cx_t"] - tbx[ev_] - R / C_MM_NS
    prompt = (dt >= T_MIN) & (dt <= T_MAX)
    out = {}
    # tracker: charged
    r0 = np.sqrt(x * x + y * y)
    r_curl = np.sqrt(px * px + py * py) / (0.3 * B_TESLA)     # MeV/c -> mm (p/0.3B, GeV, m)
    ch = prompt & np.isin(pdg, list(CHARGED)) & (ke > CH_MIN_KE) & (np.abs(z) <= TRK["zmax"]) \
        & (r0 <= TRK["rmax"]) & (r0 + 2 * r_curl >= TRK["rmin"])
    out["trk_charged"] = np.bincount(ev_[ch], minlength=n_events).astype(float)
    # tracker: photons
    g = prompt & (pdg == 22)
    gi = np.where(g)[0]
    w = np.zeros(len(ke))
    if len(gi):
        hit = _reaches(x[gi], y[gi], z[gi], px[gi], py[gi], pz[gi], TRK)
        w[gi] = photon_hit_prob(ke[gi]) * hit
    out["trk_photon"] = np.bincount(ev_, weights=w, minlength=n_events)
    out["trk_total"] = out["trk_charged"] + out["trk_photon"]
    # ECAL
    ge = g & (ke > ECAL_MIN)
    gi = np.where(ge)[0]
    reach = np.zeros(len(ke), bool)
    if len(gi):
        reach[gi] = _reaches(x[gi], y[gi], z[gi], px[gi], py[gi], pz[gi], ECAL_B) | \
                    _reaches(x[gi], y[gi], z[gi], px[gi], py[gi], pz[gi], ECAL_E)
    out["ecal_n"] = np.bincount(ev_[reach], minlength=n_events).astype(float)
    out["ecal_E"] = np.bincount(ev_[reach], weights=ke[reach], minlength=n_events)
    # context
    out["prompt_n"] = np.bincount(ev_[prompt], minlength=n_events).astype(float)
    out["all_n"] = np.bincount(ev_, minlength=n_events).astype(float)
    return out


def arrival(rec, idx, boxes, t_ip, block=5000):
    """Lateness [ns] of crossings idx where their straight line first enters one
    of the boxes, against light from the IP to that point; nan if it never does."""
    out = np.full(len(idx), np.nan)
    s = np.linspace(0, 6000, 1201)
    for a in range(0, len(idx), block):
        b = idx[a:a + block]
        p = np.stack([rec[f"cx_p{c}"][b] for c in "xyz"])
        u = p / np.maximum(np.linalg.norm(p, axis=0), 1e-30)
        X, Y, Z = (rec[f"cx_{c}"][b, None] + u[i][:, None] * s for i, c in enumerate("xyz"))
        R, Z = np.hypot(X, Y), np.abs(Z)
        ins = np.zeros(R.shape, bool)
        for q in boxes:
            ins |= (R >= q["rmin"]) & (R <= q["rmax"]) & (Z <= q["zmax"]) & (Z >= q.get("zmin", 0.0))
        j = ins.argmax(1)
        d = np.hypot(R, Z)[np.arange(len(b)), j]
        out[a:a + block] = np.where(ins.any(1), rec["cx_t"][b] - t_ip + (s[j] - d) / C_MM_NS, np.nan)
    return out


def hits(rec, t_ip):
    """Per crossing, the hits it makes with the timing taken AT THE DETECTOR.

    per_event() above applies its +-1 ns window where the particle leaves the
    nozzle. A forward particle leaving upstream of the IP is early there and yet
    can arrive with the collision products, and which shapes that favours depends
    on where their tips start. Here the window is applied where the particle enters
    the tracker or the ECAL; what counts as a hit is otherwise the same."""
    pdg, ke = np.abs(rec["cx_pdg"].astype(int)), rec["cx_ke"]
    x, y, z, r0 = rec["cx_x"], rec["cx_y"], rec["cx_z"], np.hypot(rec["cx_x"], rec["cx_y"])
    out = {k: np.zeros(len(ke)) for k in ("trk_total", "trk_intime", "ecal_n", "ecal_E", "ecal_n_intime")}
    curl = np.hypot(rec["cx_px"], rec["cx_py"]) / (0.3 * B_TESLA)
    c = np.flatnonzero(np.isin(pdg, list(CHARGED)) & (ke > CH_MIN_KE) & (np.abs(z) <= TRK["zmax"])
                       & (r0 <= TRK["rmax"]) & (r0 + 2 * curl >= TRK["rmin"]))
    g = np.flatnonzero(pdg == 22)
    late = arrival(rec, c, [TRK], t_ip)          # a curler's straight line may miss: its time at the exit
    here = rec["cx_t"][c] - t_ip - np.sqrt(x[c] ** 2 + y[c] ** 2 + z[c] ** 2) / C_MM_NS
    for idx, l, w in ((c, np.where(np.isnan(late), here, late), 1.0),
                      (g, arrival(rec, g, [TRK], t_ip), photon_hit_prob(ke[g]))):
        out["trk_total"][idx] = w * ((l >= T_MIN) & (l <= T_MAX))
        out["trk_intime"][idx] = w * ((l > -0.2) & (l < 0.3))
    g = g[ke[g] > ECAL_MIN]
    l = arrival(rec, g, [ECAL_B, ECAL_E], t_ip)
    out["ecal_n"][g] = (l >= T_MIN) & (l <= T_MAX)
    out["ecal_E"][g] = ke[g] * out["ecal_n"][g]
    out["ecal_n_intime"][g] = (l > -0.2) & (l < 0.3)
    return out


KEYS = ("trk_total", "trk_charged", "trk_photon", "ecal_n", "ecal_E", "prompt_n", "all_n")


def compare(ref_pe, pe, n_boot=400, seed=3):
    rng = np.random.default_rng(seed)
    n = len(ref_pe["all_n"])
    boot = rng.integers(0, n, (n_boot, n))
    out = {}
    for k in KEYS:
        a, b = ref_pe[k], pe[k]
        r = b.sum() / a.sum() if a.sum() > 0 else np.nan
        rb = b[boot].sum(1) / np.maximum(a[boot].sum(1), 1e-300)
        out[k] = (float(r), float(rb.std()))
    return out


def fresh():
    """Rescore the full-simulation runs on the fresh source."""
    meta = json.loads((WORK / "source2" / "source.json").read_text())
    chunks, e_in, _ = ev.split_source(WORK / "source2" / "source.hepmc", 4, WORK / "chunks_s2")
    n = len(e_in)
    n_dec = n * meta["n_decays"] / meta["n_events"]
    tbx = bunch_times(WORK / "source2" / "source.hepmc")
    runs = {"k4geo": WORK / "runs_fresh" / "k4geo",
            "e030 (10 deg)": WORK / "runs_fresh" / "bo_best",
            "robust optimum": WORK / "runs_fresh" / "bo_robust",
            "e030, back 45 cm": WORK / "runs_mass" / "r45",
            "e030, back 35 cm": WORK / "runs_mass" / "r35",
            "e030, back 25 cm": WORK / "runs_mass" / "r25",
            "e030, 12.5 deg": WORK / "bounds" / "angle12.5",
            "e030, 15 deg": WORK / "bounds" / "angle15.0"}
    pes = {}
    for name, d in runs.items():
        if (d / "c0" / "run" / "leak.hepmc").exists():
            pes[name] = per_event(from_leak_files(d, chunks), tbx, n)
    ref = pes["k4geo"]
    table = {}
    for name, pe in pes.items():
        table[name] = {"ratios": compare(ref, pe),
                       "per_decay": {k: float(pe[k].sum() / n_dec) for k in KEYS}}
    (WORK / "table_occupancy_fresh.json").write_text(json.dumps(table, indent=1))
    print(f"{'design':18s} {'tracker':>13s} {'trk charged':>13s} {'trk photon':>13s} "
          f"{'ECAL n':>13s} {'ECAL E':>13s} {'prompt':>8s} {'all':>8s}")
    for name, row in table.items():
        r = row["ratios"]
        f = lambda k: f"{r[k][0]:.2f}+-{r[k][1]:.2f}"
        print(f"{name:18s} {f('trk_total'):>13s} {f('trk_charged'):>13s} {f('trk_photon'):>13s} "
              f"{f('ecal_n'):>13s} {f('ecal_E'):>13s} {r['prompt_n'][0]:8.2f} {r['all_n'][0]:8.2f}")
    k = table["k4geo"]["per_decay"]
    print("k4geo per decay: tracker hits/layer %.3f (charged %.3f, photon %.3f); ECAL photons %.2f, %.1f MeV"
          % (k["trk_total"], k["trk_charged"], k["trk_photon"], k["ecal_n"], k["ecal_E"]))
    return table


if __name__ == "__main__":
    fresh() if sys.argv[1:] == ["fresh"] else None
