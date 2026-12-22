"""High-precision neutron physics check (FTFP_BERT_HP) of the improvements.

Neutron transport below 20 MeV with evaluated data (G4NDL) is ~7.5x slower,
so this runs 500 fresh decays per design, all on the same events, paired
against k4geo with the same physics. Counts are given in total and PROMPT
(within 1 ns of the bunch crossing, time of flight from the IP removed):
with HP, neutrons thermalise and are captured in the tungsten and the
borated liner, and their capture gammas arrive microseconds late.

    python3 hp_check.py run [--with-round2]
    python3 hp_check.py table      # also draws the standard figures
    python3 hp_check.py figs
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import nozzle as nzm  # noqa: E402
import shape  # noqa: E402
from hepmc_io import read_events  # noqa: E402

WORK = HERE / "work"
HP = WORK / "hp"
N_EV = 500
C_CM_NS = 29.9792458


def e030():
    evals = json.loads((HERE / "results" / "bo_evals.json").read_text())
    return shape.Tip(**next(e for e in evals if e["tag"] == "e030")["tip"])


def designs(with_round2=False):
    d = {"k4geo": shape.TipNozzle(shape.Tip(), "k4geo"),
         "e030": shape.TipNozzle(e030(), "optimised tip e030, 10 deg"),
         "e030_r35": shape.TipNozzle(e030(), "e030 on a 35 cm back (12.8 t)", back=nzm.Nozzle(r_end=35.0)),
         "e030_15deg": shape.TipNozzle(e030(), "e030 in a 15 deg cone", back=nzm.Nozzle(angle_deg=15.0))}
    if with_round2:
        import round2
        rep = json.loads((round2.R2 / "report.json").read_text())
        if rep["best"][0]["tag"] == "r001":       # e030 itself: nothing new to run
            return d
        t = rep["best"][0]["tip"]
        tip = round2.Tip2(t["z_tip"], t["r_mouth"], tuple(t[f"r{z:g}"] for z in round2.Z_CTRL))
        d["round2"] = Round2Nozzle(tip, f"round-2 best ({rep['best'][0]['tag']})")
    return d


class Round2Nozzle:
    def __init__(self, tip, label):
        self.tip, self.label = tip, label

    def validate(self):
        assert not self.tip.violations(), self.tip.violations()
        return self

    def write(self, path):
        import round2
        Path(path).write_text(round2.gdml(self.tip))

    def to_dict(self):
        return {"round2_tip": self.tip.to_dict(), "label": self.label}


def chunks():
    return ev.split_source(WORK / "source2" / "source.hepmc", 4, WORK / f"chunks_s2_n{N_EV}", N_EV)


def run(with_round2=False):
    ch, _, _ = chunks()
    for name, nz in designs(with_round2).items():
        print(name, flush=True)
        ev.evaluate(nz.validate(), ch, HP / name, physics_list="FTFP_BERT_HP")


def bunch_times():
    """Per event (split_source order): when the bunch crosses the IP [ns]."""
    events = list(read_events(WORK / "source2" / "source.hepmc"))
    order = np.random.default_rng(11).permutation(len(events))
    events = [events[i] for i in order][:N_EV]
    t = np.empty(len(events))
    for i, e in enumerate(events):
        ps = e["particles"]
        t[i] = (-ps[0]["z"] / 10 / C_CM_NS) if e["attrs"].get("origin") == "drift" \
            else min(p["t"] for p in ps) + 600.0 / C_CM_NS
    return t


def prompt(res, tbx, window=1.0):
    """The record restricted to crossings within `window` ns of the bunch."""
    ev_ = res["cx_event"].astype(int)
    R = np.sqrt(res["cx_x"] ** 2 + res["cx_y"] ** 2 + res["cx_z"] ** 2) / 10
    dt = res["cx_t"] - tbx[ev_] - R / C_CM_NS
    m = dt < window
    out = {k: (v[m] if k.startswith("cx_") else v) for k, v in res.items()}
    return out


def table(with_round2=False):
    meta = json.loads((WORK / "source2" / "source.json").read_text())
    n = N_EV
    n_dec = n * meta["n_decays"] / meta["n_events"]
    tbx = bunch_times()
    res = {k: dict(np.load(HP / k / "result.npz", allow_pickle=True))
           for k in designs(with_round2) if (HP / k / "result.npz").exists()}
    ref = res["k4geo"]
    import occupancy as occ
    tbx_o = occ.bunch_times(WORK / "source2" / "source.hepmc", N_EV)
    oref = occ.per_event(ref, tbx_o, n)
    out = {}
    for k, r in res.items():
        row = {"per_decay_all": ev.summary(r, n, n_dec),
               "per_decay_prompt": ev.summary(prompt(r, tbx), n, n_dec)}
        for q in ("N", "N_gamma", "N_neutron", "E"):
            row[q] = ev.paired_ratio(ref, r, n, q)
            row[q + "_prompt"] = ev.paired_ratio(prompt(ref, tbx), prompt(r, tbx), n, q)
        row["occupancy"] = occ.compare(oref, occ.per_event(r, tbx_o, n))
        out[k] = row
        o = row["occupancy"]
        print(f"{k:11s} OCCUPANCY tracker {o['trk_total'][0]:.2f}+-{o['trk_total'][1]:.2f} "
              f"ECAL photons {o['ecal_n'][0]:.2f}+-{o['ecal_n'][1]:.2f} ECAL E {o['ecal_E'][0]:.2f}")
        print(f"{k:11s} all: N {row['N'][0]:.2f}+-{row['N'][1]:.2f} g {row['N_gamma'][0]:.2f} "
              f"n {row['N_neutron'][0]:.2f} E {row['E'][0]:.2f} | prompt: N {row['N_prompt'][0]:.2f}"
              f"+-{row['N_prompt'][1]:.2f} g {row['N_gamma_prompt'][0]:.2f} n {row['N_neutron_prompt'][0]:.2f}"
              f" | k4geo-normalised per decay: all {row['per_decay_all']['N']:.1f}, "
              f"prompt {row['per_decay_prompt']['N']:.1f}")
    (WORK / "table_hp.json").write_text(json.dumps(out, indent=1, default=float))
    figs(with_round2)
    return out


LABELS = {"k4geo": "k4geo", "e030": "e030", "e030_r35": "e030, back 35 cm",
          "e030_15deg": "e030, 15° cone", "round2": "round 2"}


def figs(with_round2=False):
    """Standard figures (standard_figs.py): emerging spectra, r-z deposition
    maps and ratio maps to k4geo, all with FTFP_BERT_HP."""
    import standard_figs
    meta = json.loads((WORK / "source2" / "source.json").read_text())
    n_dec = N_EV * meta["n_decays"] / meta["n_events"]
    runs = [(LABELS[k], HP / k) for k in designs(with_round2) if (HP / k / "result.npz").exists()]
    for p in standard_figs.make(runs, n_dec, "hp"):
        print(p)


if __name__ == "__main__":
    w = "--with-round2" in sys.argv
    {"run": run, "table": table, "figs": figs}[sys.argv[1]](w)
