"""The best bore of collimate_bo.py in the full, unstaged simulation.

The search uses a fast version (k4geo's 1-2 m section simulated once, no energy
map). Here the chosen shape goes through the whole geometry on the same decays
as work/runs_ir_maps/k4geo, with the deposition map and the emerging spectra,
then through FTFP_BERT_HP on the first 500 events.

    python3 winner.py full b020      # work/runs_ir_maps/b020, results/winner.json
    python3 winner.py maps b020      # standard figures against k4geo
    python3 winner.py hp b020        # work/hp_ir/{k4geo,b020}, results/winner_hp.json
    python3 winner.py again s017_pipe s022_pipe   # results/winner.json from finished runs
    python3 winner.py fig b020       # cross section, and all shapes tried
"""
import json
import sys

import numpy as np

import collimate as col
import evaluate as ev
import layers as L
import nozzle as nzm
import occupancy as occ
import shape

RUNS = L.WORK / "runs_ir_maps"
HP = L.WORK / "hp_ir"
N_HP = 500
RES = L.HERE / "results"


class BoreNozzle:
    """A collimate.Bore as a complete nozzle for evaluate.evaluate."""

    def __init__(self, name):
        self.name, self.tip = name, None
        if (L.WORK / "pool" / "std" / name.removesuffix("_pipe") / "shape.json").exists() and name[0] in "stpgx127cn":
            import pool                                  # a shape of search.py or round4.py
            self.tip = pool.stored(name)
        self.bore = self.tip or col.design(name)

    def validate(self):
        self.bore.check()
        return self

    def write(self, path):
        if self.tip:
            import round2
            path.write_text(round2.gdml(self.tip))
        else:
            path.write_text(shape.gdml(self.bore))

    def to_dict(self):
        return {"bore": self.bore.points, "label": self.name}


def at_detector(rec, t, n):
    """occupancy.hits per decay: the timing window applied at the detector."""
    e = rec["cx_event"].astype(int)
    h = occ.hits({**rec, "cx_t": rec["cx_t"] - t[e]}, 0.0)
    return {k: np.bincount(e, v, minlength=n) for k, v in h.items()}


def compare(runs, name, n):
    """name against k4geo: occupancy ratios and everything that emerges."""
    t = occ.bunch_times(L.SRC / "source.hepmc", n)
    rec = {k: dict(np.load(runs / k / "result.npz", allow_pickle=True)) for k in ("k4geo", name)}
    pe = {k: at_detector(r, t, n) for k, r in rec.items()}
    b = np.random.default_rng(3).poisson(1.0, (400, n)).astype(np.float32)
    r = {k: [float(pe[name][k].sum() / v.sum()), float(((b @ pe[name][k]) / (b @ v)).std())]
         for k, v in pe["k4geo"].items()}
    print({k: (round(v.sum(), 1), round(pe[name][k].sum(), 1)) for k, v in pe["k4geo"].items()})
    r["energy"] = ev.paired_ratio(rec["k4geo"], rec[name], n, "E")
    r["neutrons"] = ev.paired_ratio(rec["k4geo"], rec[name], n, "N_neutron")
    for k, v in r.items():
        print(f"{k:12s} {v[0]:.3f} +- {v[1]:.3f}")
    return r


def full(name):
    ch, _, _ = L.chunks()
    ev.evaluate(BoreNozzle(name).validate(), ch, RUNS / name)
    r = compare(RUNS, name, sum(c[2] for c in ch))
    f = RES / "winner.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, name: r}, indent=1, default=float))


def again(*names):
    """Rewrite results/winner.json from finished runs."""
    n = sum(c[2] for c in L.chunks()[0])
    (RES / "winner.json").write_text(json.dumps({k: compare(RUNS, k, n) for k in names}, indent=1, default=float))


def maps(name):
    import standard_figs as sf
    n = sum(c[2] for c in L.chunks()[0])
    for p in sf.make([("k4geo", RUNS / "k4geo"), (name.removesuffix("_pipe"), RUNS / name)], sf.n_decays_of(L.SRC, n), "win"):
        print(p)


def hp(name):
    ch, _, _ = ev.split_source(L.SRC / "source.hepmc", 4, L.WORK / f"chunks_ir_n{N_HP}", N_HP)
    for k in ("k4geo", name):
        print(k, flush=True)
        ev.evaluate(BoreNozzle(k).validate(), ch, HP / k, physics_list="FTFP_BERT_HP", mesh=False)
    r = compare(HP, name, N_HP)
    (RES / "winner_hp.json").write_text(json.dumps({name: r}, indent=1, default=float))


def fig(name):
    import standard_figs as sf
    plt = sf.plt
    k4 = nzm.Nozzle()
    waist = [(100.01, 0.3), (150.0, k4.r_bore(150.0))]

    def bare(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # cross section; r is stretched ~10x against z
    f, ax = plt.subplots(figsize=(6.4, 2.7))
    zz = np.linspace(6, 150, 3000)
    pts = col.design(name).points + waist
    zw = zz[zz >= pts[0][0]]
    inner = np.interp(zw, *zip(*pts))
    outer = np.array([min(shape.r_out(z), k4.r_out(z)) for z in zw])
    ax.fill_between(zw, inner, np.minimum(outer, 4.0), color="#b9c4d0", lw=0)
    ax.plot(zw, inner, color="#22303c", lw=0.9)
    old = np.interp(zz, *zip(*(col.DESIGNS["k4geo"].points + waist)))
    ax.plot(zz, old, color="#b5482f", lw=0.8, ls=(0, (4, 2)))
    ax.plot(zz, [nzm.stay_clear(z) for z in zz], color="0.35", lw=0.6, ls=":")
    ax.text(18, 0.68, "k4geo bore", color="#b5482f", fontsize=8)
    ax.text(8, 0.1, "kept clear for the beam", color="0.35", fontsize=8)
    ax.text(124, 2.3, "tungsten", color="#22303c", fontsize=8, ha="center")
    ax.set(xlim=(0, 150), ylim=(0, 4), xlabel="distance from the collision point [cm]", ylabel="radius [cm]")
    bare(ax)
    sf.save_pdf(f, sf.OUT / f"win_section_{name}")
    plt.close(f)

    # every shape tried
    d = json.loads((RES / "collimate_bo.json").read_text())["ranked"]
    c = json.loads((RES / "collimate.json").read_text())
    f, ax = plt.subplots(figsize=(4.6, 3.4))
    for e in d:
        x, y = e["ratios"]["trk_total"], e["ratios"]["ecal_n"]
        hand = not e["tag"].startswith("b")
        ax.plot(x, y, "o", ms=3.2, mfc="w" if hand else "0.45", mec="0.45", mew=0.7)
        if e["tag"] in {name, "b024"}:
            ax.errorbar(x, y, xerr=e["sd"][0], yerr=e["sd"][1], fmt="o", ms=4.5, color="#22303c", lw=0.7)
            ax.annotate(e["tag"], (x, y), (9, 4), textcoords="offset points", fontsize=8)
    for k in ("k4geo", "e030"):
        x, y = c[k]["ratios"]["trk_total"][0], c[k]["ratios"]["ecal_n"][0]
        ax.plot(x, y, "o", ms=4.5, color="#b5482f")
        ax.annotate(k, (x, y), (-6, 5), textcoords="offset points", ha="right", fontsize=8, color="#b5482f")
    ax.set(xscale="log", yscale="log", xlabel="tracker hits relative to k4geo",
           ylabel="ECAL photons relative to k4geo", xlim=(0.14, 2.1), ylim=(0.075, 1.2))
    for a, t in ((ax.xaxis, (0.2, 0.5, 1, 2)), (ax.yaxis, (0.1, 0.2, 0.5, 1))):
        a.set_major_locator(plt.FixedLocator(t))
        a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_locator(plt.NullLocator())
    bare(ax)
    sf.save_pdf(f, sf.OUT / "win_all_shapes")
    plt.close(f)


if __name__ == "__main__":
    {"full": full, "maps": maps, "hp": hp, "fig": fig, "again": again}[sys.argv[1]](*sys.argv[2:])
