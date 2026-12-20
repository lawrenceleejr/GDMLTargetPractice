"""Diagnostic: what crosses the IP plane toward the downstream nozzle.

The k4geo geometry plus a thin vacuum disk `Probe` at z = 0 (r < 2.29 cm,
1 mm thick). Every track entering it is recorded but NOT stopped, so the
showers proceed as usual.

    python3 probe.py --events 300        # first chunk of the scan's events
"""
import argparse
import shutil
import subprocess
import os
from pathlib import Path

import numpy as np
import yaml

import evaluate as E
import nozzle as N
from hepmc_io import read_events

HERE = Path(__file__).resolve().parent


def probe_gdml(nz):
    g = N.gdml(nz)
    g = g.replace("  </solids>", '    <tube name="Probe_s" rmin="0" rmax="2.29" z="0.1" '
                  'deltaphi="360" aunit="deg" lunit="cm"/>\n  </solids>')
    g = g.replace('    <volume name="World">', '    <volume name="Probe"><materialref ref="Vacuum"/>'
                  '<solidref ref="Probe_s"/></volume>\n    <volume name="World">')
    g = g.replace('      <physvol name="BeamPipe_pv">', '      <physvol name="Probe_pv">'
                  '<volumeref ref="Probe"/></physvol>\n      <physvol name="BeamPipe_pv">')
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=300)
    ap.add_argument("--work", default=str(HERE / "work"))
    a = ap.parse_args()
    work = Path(a.work)
    d = work / "probe"
    d.mkdir(parents=True, exist_ok=True)
    (d / "nozzle.gdml").write_text(probe_gdml(N.Nozzle()))
    chunks, _, _ = E.split_source(work / "source" / "source.hepmc", 4, work / "chunks_n1200", 1200)
    shutil.copy(chunks[0][0], d / "chunk0.hepmc")
    cfg = E.stage2_config("nozzle.gdml", "chunk0.hepmc", a.events, 99)
    cfg["geant4"].update({"exit_hepmc": "probe.hepmc", "exit_volume": "Probe",
                          "exit_enter": True, "exit_kill": False})
    (d / "probe.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ)
    env.setdefault("GDMLTP_IMAGE_GEANT4", "gdmltp-nozzle")
    if not (d / "run" / "probe.hepmc").exists():
        subprocess.run(["gdmltp", "run", "--config", "probe.yaml", "-o", "run"],
                       cwd=d, env=env, check=True)

    rows = []
    for ev in read_events(d / "run" / "probe.hepmc"):
        for p in ev["particles"]:
            if abs(p["pdg"]) in (12, 14, 16) or p["pz"] <= 0:
                continue
            rows.append((abs(p["pdg"]), p["e"] - p["m"], np.hypot(p["x"], p["y"]),
                         np.hypot(p["px"], p["py"]) / p["pz"]))
    P = np.array(rows)
    for pdg, name in ((22, "photons"), (11, "e+-")):
        m = P[:, 0] == pdg
        ke, r, th = P[m, 1], P[m, 2], P[m, 3]
        o = np.argsort(r)
        r90 = np.interp(0.9, np.cumsum(ke[o]) / ke.sum(), r[o])
        o = np.argsort(th)
        th90 = np.interp(0.9, np.cumsum(ke[o]) / ke.sum(), th[o])
        print(f"{name}: {m.sum() / a.events:.1f} per decay, {ke.sum() / a.events / 1e3:.1f} GeV; "
              f"median r {np.median(r):.2f} mm, theta {1e3 * np.median(th):.1f} mrad; "
              f"90% of energy within r < {r90:.2f} mm, theta < {1e3 * th90:.2f} mrad")


if __name__ == "__main__":
    main()
