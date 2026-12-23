"""Geant4 backend: render a Geant4 macro from the common RunConfig and run g4sim.

`build_macro` emits the full messenger surface g4sim exposes (energy modes,
seeds, angular spread, arbitrary spectra) -- not just the mono-energy subset the
old flag-only path produced. Every command here is one g4sim already understands
(see g4sim/PrimaryGeneratorMessenger.cc, DetectorMessenger.cc, RunActionMessenger.cc).
"""
import os
import shutil
from pathlib import Path

from .base import Backend, Prepared, image_override

DEFAULT_IMAGE = "ghcr.io/lawrenceleejr/gdmltargetpractice:main"
GENERATED_MACRO = "gdmltp_run.mac"
BEAM_FILE = "beam.dat"


def _progress(events):
    # print progress often enough for a smooth host-side bar (~100 updates),
    # but never every-single-event on very large runs
    try:
        return max(1, int(events) // 100)
    except (TypeError, ValueError):
        return 100


_NEUTRINO_PDGS = {12, -12, 14, -14, 16, -16}
DEFAULT_NU_BIAS = 5.0e12          # matches the repo's hand-written neutrino macros


def _neutrino_bias_lines(cfg):
    """Geant4's built-in neutrino processes have cross sections so small that
    unbiased runs record essentially no interactions; g4sim's G4VBiasingOperator
    command enables them and scales the cross sections via the G4EmParameters C++
    API. (Earlier this emitted the /physics_lists/em/Nu* UI commands, but those
    are not registered in every Geant4 build -- and an unknown command aborts the
    batch regardless of /control/suppressAbortion -- so we drive the API through
    our own always-present command instead.)

    geant4.neutrino_bias: auto (default: on when the primary is a neutrino),
    on/off, or a mapping {enable, factor, cc_bias, nc_bias, nucleus_bias,
    detector_name}.
    """
    raw = cfg.geant4.get("neutrino_bias", "auto")
    if isinstance(raw, bool):                     # YAML 1.1: on/off arrive as bools
        raw = {"enable": "on" if raw else "off"}
    elif isinstance(raw, str):
        raw = {"enable": raw}
    elif not isinstance(raw, dict):
        raw = {"enable": "auto"}

    enable = raw.get("enable", "auto")
    if isinstance(enable, bool):
        enable = "on" if enable else "off"
    if enable == "off":
        return []
    if enable == "auto":
        pdg = cfg.beam.pdg_code()
        if pdg not in _NEUTRINO_PDGS:
            return []

    alias_names = ["TAUNUNUCBIASCC", "TAUNUNUCBIASNC", "TAUANUNUCBIASCC",
                   "TAUANUNUCBIASNC", "MUNUNUCBIASCC", "MUNUNUCBIASNC",
                   "MUANUNUCBIASCC", "MUANUNUCBIASNC", "ELNUNUCBIASCC",
                   "ELNUNUCBIASNC", "ELANUNUCBIASCC", "ELANUNUCBIASNC",
                   "NUELECCCBIAS", "NUELECNCBIAS"]
    bias_names = ["TauNuNucleusCcBias", "TauNuNucleusNcBias",
                  "TauANuNucleusCcBias", "TauANuNucleusNcBias", 
                  "MuNuNucleusCcBias", "MuNuNucleusNcBias",
                  "MuANuNucleusCcBias", "MuANuNucleusNcBias",
                  "ElNuNucleusCcBias", "ElNuNucleusNcBias","ElANuNucleusCcBias",
                  "ElANuNucleusNcBias", "NuElectronCcBias", "NuElectronNcBias"]

    factor = float(raw.get("factor", DEFAULT_NU_BIAS))
    cmd_prefix = f"/custom/biasing/"
    cmd_list = []
    for i in range(len(alias_names)):
        cmd_list.append(cmd_prefix + bias_names[i] + " " + \
            str(raw.get(alias_names[i], factor)))

    return cmd_list

def _exit_hepmc_lines(cfg):
    """`geant4.exit_hepmc` -> the /analysis/exit* commands (see g4sim/ExitWriter).

    Writes the particles LEAVING a volume as HepMC3 -- a scoring-plane /
    phase-space file. g4sim also READS HepMC3 (`/gun/hepmcFile`), so this is how
    one run feeds the next: stage 1 records what crosses the surface, stage 2
    replays it as its primaries. Everything but the filename is optional:

      exit_hepmc:   exit.hepmc     # enables the export
      exit_volume:  Detector       # default World = everything that escapes
      exit_min_ke:  "1 MeV"        # skip soft crossings (shower exits are huge)
      exit_kill:    true           # stop tracks at the surface (staged runs)
      exit_volume:  [TipZone, Detector]   # several: status 1, then 100 + i
      lineage:      lineage.csv    # ancestry of the crossings of the first volume
      lineage_pdg:  [22, 11, -11]  # ... of these particles only
      lineage_max_ns: 600          # ... and not later than this global time
    """
    path = cfg.geant4.get("exit_hepmc")
    if not path:
        return []
    lines = [f"/analysis/exitHepMC {path}"]
    volume = cfg.geant4.get("exit_volume")
    if volume:
        # a list watches several volumes: crossings of the first get HepMC
        # status 1 (replayable by /gun/hepmcFile), of the i-th 100 + i
        if isinstance(volume, (list, tuple)):
            volume = ",".join(str(v) for v in volume)
        lines.append(f"/analysis/exitVolume {volume}")
    min_ke = cfg.geant4.get("exit_min_ke")
    if min_ke:
        lines.append(f"/analysis/exitMinKE {min_ke}")
    if cfg.geant4.get("exit_kill"):
        lines.append("/analysis/exitKill true")
    if cfg.geant4.get("exit_enter"):
        lines.append("/analysis/exitEnter true")
    if "exit_kill_first_only" in cfg.geant4:
        # with several exit volumes: stop tracks at the first only, the others
        # are scoring planes that record and pass tracks through
        lines.append("/analysis/exitKillFirstOnly "
                     f"{'true' if cfg.geant4['exit_kill_first_only'] else 'false'}")
    pdgs = cfg.geant4.get("exit_pdg_secondary")
    if pdgs:
        # only these particles are recorded at the 2nd..n-th exit volumes
        lines.append("/analysis/exitPdgSecondary " + ",".join(str(int(p)) for p in pdgs))
    if cfg.geant4.get("exit_info"):
        lines.append(f"/analysis/exitInfo {cfg.geant4['exit_info']}")
    if cfg.geant4.get("lineage"):
        # step history of every recorded crossing and of all its ancestors
        lines.append(f"/analysis/lineage {cfg.geant4['lineage']}")
        if cfg.geant4.get("lineage_pdg"):
            lines.append("/analysis/lineagePdg " + ",".join(str(int(p)) for p in cfg.geant4["lineage_pdg"]))
        if cfg.geant4.get("lineage_max_ns"):
            lines.append(f"/analysis/lineageMaxTime {float(cfg.geant4['lineage_max_ns'])} ns")
    return lines


def _pre_init_lines(cfg):
    """Commands that must precede /run/initialize (physics-list options).

      synchrotron: true   # G4SynchrotronRadiation for e+- in magnetic fields
      pre_init: [...]     # any other PreInit-state command, verbatim
    """
    g = cfg.geant4
    lines = []
    if g.get("synchrotron"):
        lines.append("/physics_lists/em/SyncRadiation true")
    lines += list(g.get("pre_init", []) or [])
    return lines


def _post_init_lines(cfg):
    """Run-control knobs applied after /run/initialize, before /run/beamOn.

      record_steps: false   # drop step_* (a TeV shower is ~1e7 steps)
      record_tracks: false  # drop trk_*
      roulette: {below_MeV: 1000, keep: 0.01, beyond_z_cm: 105, deeper_cm: 1.5}
                            # thin EM showers: a branch of energy E below 1 GeV carries
                            # weight min(1000/E, 1/keep) (in the lineage leaks file);
                            # beyond_z_cm, deeper_cm: only those born at larger |z|, or
                            # deeper than that inside dense material; near_below_MeV,
                            # near_keep: a milder thinning for all others
      kill_after_ns: 50     # stop every track later than this (prompt-only scoring)
      cuts: "0.7 mm"        # /run/setCut (production-threshold range)
      volume_fields:        # magnet apertures: one field per logical volume
        - {volume: Q1vac, quad: 250}          # gradient, T/m
        - {volume: D1vac, dipole: "0 2 0"}    # tesla
      region_cuts:          # production cut of some volumes only
        - {volumes: [Si0, Skin0], cut_um: 10}
      sensors: [Si0]        # per-track energy deposits -> sensor_file
      sensor_file: sensors.csv
      commands: [...]       # anything else, verbatim
    """
    g = cfg.geant4
    lines = []
    if "record_steps" in g:
        lines.append(f"/analysis/recordSteps {'true' if g['record_steps'] else 'false'}")
    if "record_tracks" in g:
        lines.append(f"/analysis/recordTracks {'true' if g['record_tracks'] else 'false'}")
    if g.get("roulette"):
        r = g["roulette"]
        lines.append(f"/analysis/roulette {float(r['below_MeV'])} {float(r['keep'])} "
                     f"{float(r.get('beyond_z_cm', 0))} {float(r.get('deeper_cm', 0))} "
                     f"{float(r.get('near_below_MeV', 0))} {float(r.get('near_keep', 0))}")
    if g.get("kill_after_ns"):
        lines.append(f"/analysis/killAfter {float(g['kill_after_ns'])} ns")
    if g.get("cuts"):
        lines.append(f"/run/setCut {g['cuts']}")
    if g.get("solenoid"):
        s = g["solenoid"]
        lines.append(f"/detector/solenoid {float(s['tesla'])} {float(s['radius_m'])} "
                     f"{float(s['half_length_m'])}")
    for f in g.get("volume_fields", []) or []:
        if "quad" in f:
            lines.append(f"/detector/volumeField {f['volume']} quad {float(f['quad'])}")
        else:
            b = str(f["dipole"]).replace(",", " ")
            lines.append(f"/detector/volumeField {f['volume']} dipole {b}")
    for r in g.get("region_cuts", []) or []:
        lines.append(f"/detector/regionCut {float(r['cut_um'])} " + " ".join(r["volumes"]))
    if g.get("sensors"):
        lines.append("/analysis/sensorVolumes " + ",".join(g["sensors"]))
        lines.append(f"/analysis/sensorFile {g.get('sensor_file', 'sensors.csv')}")
    lines += _edep_mesh_lines(cfg)
    lines += list(g.get("commands", []) or [])
    return lines


EDEP_MESH_DEFAULTS = {"rmax_cm": 60.0, "halfz_cm": 620.0, "n_r": 120, "n_z": 620,
                      "file": "edep_mesh.csv"}


def _edep_mesh_lines(cfg):
    """`geant4.edep_mesh`: deposited energy on a cylindrical r-z mesh around
    the beam (z) axis, written after the run as CSV (G4ScoringManager).

      edep_mesh: {rmax_cm: 60, halfz_cm: 620, n_r: 120, n_z: 620, file: edep_mesh.csv}
      edep_mesh: true          # the defaults above
      edep_mesh: {..., fluence: [charged, neutron, gamma]}   # + fluence maps
                               # (/cm2, fluence_<kind>.csv)
    """
    m = _edep_mesh(cfg)
    if m is None:
        return []
    lines = ["/score/create/cylinderMesh edep",
             f"/score/mesh/cylinderSize {m['rmax_cm']} {m['halfz_cm']} cm",
             f"/score/mesh/nBin {int(m['n_r'])} {int(m['n_z'])} 1",
             "/score/quantity/energyDeposit eDep MeV"]
    for kind in m.get("fluence", []) or []:
        # track length per cell volume = fluence [/cm2]; a filter applies to
        # the quantity defined just before it
        lines.append(f"/score/quantity/cellFlux {FLUENCE_Q[kind]} percm2")
        lines.append(FLUENCE_FILTER[kind])
    return lines + ["/score/close"]


FLUENCE_Q = {"charged": "chFlux", "neutron": "nFlux", "gamma": "gFlux"}
FLUENCE_FILTER = {"charged": "/score/filter/charged chargedFilter",
                  "neutron": "/score/filter/particle neutronFilter neutron",
                  "gamma": "/score/filter/particle gammaFilter gamma"}


def _edep_mesh(cfg):
    m = cfg.geant4.get("edep_mesh")
    if not m:
        return None
    return {**EDEP_MESH_DEFAULTS, **(m if isinstance(m, dict) else {})}


def _post_run_lines(cfg):
    """After /run/beamOn: dump the scoring mesh, then `post_run` verbatim."""
    lines = []
    m = _edep_mesh(cfg)
    if m is not None:
        lines.append(f"/score/dumpQuantityToFile edep eDep {m['file']}")
        for kind in m.get("fluence", []) or []:
            lines.append(f"/score/dumpQuantityToFile edep {FLUENCE_Q[kind]} fluence_{kind}.csv")
    lines += list(cfg.geant4.get("post_run", []) or [])
    return lines


def _with_post_run(cfg, text):
    tail = _post_run_lines(cfg)
    return text + ("\n".join(tail) + "\n" if tail else "")


def build_macro(cfg, beam_file=None) -> str:
    return _with_post_run(cfg, _build_macro(cfg, beam_file))


def _build_macro(cfg, beam_file=None) -> str:
    """Render `cfg` to Geant4 macro text.

    Order matters only in that /analysis/neutrinoMode, the seed and the field
    must precede /run/beamOn (branches/field are set up at run start); the gun
    commands are state-flexible. We keep the historical layout:
    readGDML -> initialize -> neutrinoMode -> [seed] -> [field] -> gun -> beamOn.

    When `beam_file` is given (host-sampled distributions / Twiss), the per-event
    gun block is replaced by a single `/gun/beamFile`, and g4sim replays one
    sampled primary per event.
    """
    beam = cfg.beam
    e = beam.energy
    gdml_name = Path(cfg.gdml).name if cfg.gdml else ""
    nmode = cfg.geant4.get("neutrino_mode", "auto")

    lines = [f"/detector/readGDML {gdml_name}"]
    lines += _pre_init_lines(cfg)            # physics options: PreInit only
    lines += [
        "/run/initialize",
        f"/analysis/neutrinoMode {nmode}",
    ]
    lines += _neutrino_bias_lines(cfg)       # must follow /run/initialize
    lines += _exit_hepmc_lines(cfg)          # must precede /run/beamOn
    lines += _post_init_lines(cfg)
    if cfg.run.seed is not None:
        lines.append(f"/random/setSeeds {int(cfg.run.seed)} {int(cfg.run.seed) + 1}")
    field = cfg.geant4.get("field")
    if field:
        lines.append(f"/detector/setGlobalField {field}")

    hepmc_in = cfg.geant4.get("hepmc_input")
    if hepmc_in:
        # primaries from a HepMC3 file (e.g. the exit record of an earlier
        # stage): one file event per Geant4 event, the beam block is unused
        lines.append(f"/gun/hepmcFile {Path(hepmc_in).name}")
        lines.append(f"/run/printProgress {_progress(cfg.run.events)}")
        lines.append(f"/run/beamOn {int(cfg.run.events)}")
        return "\n".join(lines) + "\n"

    if beam_file:
        lines.append(f"/gun/beamFile {beam_file}")
        lines.append(f"/run/printProgress {_progress(cfg.run.events)}")
        lines.append(f"/run/beamOn {int(cfg.run.events)}")
        return "\n".join(lines) + "\n"

    if beam.is_pdg():
        lines.append(f"/gun/particlePDG {beam.pdg}")
    else:
        lines.append(f"/gun/particle {beam.particle}")
    lines.append(f"/gun/energyMode {e.mode}")
    if e.mode == "gauss" and e.sigma:
        lines.append(f"/gun/gaussSigma {e.sigma}")
    if e.mode == "exp":
        if e.min:
            lines.append(f"/gun/energyMin {e.min}")
        if e.max:
            lines.append(f"/gun/energyMax {e.max}")
    if e.mode == "arb":
        lines.append("/gun/clearEnergyBins")
        for b in e.bins:
            lines.append(f"/gun/addEnergyBin {b['value']} {b['weight']}")
    else:
        lines.append(f"/gun/energy {e.value}")

    if beam.angle_sigma:
        lines.append(f"/gun/angleSigma {beam.angle_sigma}")
    lines.append(f"/gun/position {beam.position}")
    lines.append(f"/gun/direction {beam.direction}")
    lines.append(f"/run/printProgress {_progress(cfg.run.events)}")
    lines.append(f"/run/beamOn {int(cfg.run.events)}")
    return "\n".join(lines) + "\n"


class Geant4Backend(Backend):
    name = "geant4"
    default_image = DEFAULT_IMAGE

    def image_for(self, cfg) -> str:
        img = image_override(self.name) or self.default_image
        if cfg.geant4.get("celeritas"):
            # tag variant: ...:main -> ...:main-celeritas
            if ":" in img:
                repo, tag = img.rsplit(":", 1)
                return f"{repo}:{tag}-celeritas"
            return f"{img}:latest-celeritas"
        return img

    def celer_disable(self, cfg) -> bool:
        # The Celeritas EM offload assumes zero field; disable it when a field
        # is set (mirrors the historical run.py behavior).
        return bool(cfg.geant4.get("field"))

    def prepare(self, cfg, outdir, image=None) -> Prepared:
        outdir = Path(outdir)
        if cfg.mac:
            macro_name = Path(cfg.mac).name
            src = Path(cfg.mac)
            if src.resolve().parent != outdir.resolve() and src.exists():
                shutil.copy(src, outdir / macro_name)
        elif cfg.geant4.get("hepmc_input"):
            src = Path(cfg.geant4["hepmc_input"])
            if not src.exists():
                from ..config import ConfigError
                raise ConfigError(f"geant4.hepmc_input: no such file {src}")
            if src.resolve().parent != outdir.resolve():
                dst = outdir / src.name
                if dst.exists():
                    dst.unlink()
                # HepMC files of a shower stage run to GB: hard-link when the
                # run directory is on the same filesystem, copy otherwise
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy(src, dst)
            macro_name = GENERATED_MACRO
            (outdir / macro_name).write_text(build_macro(cfg))
        elif cfg.beam.needs_sampling():
            from .. import beam as beammod
            s = beammod.sample(cfg, int(cfg.run.events), seed=cfg.run.seed)
            beammod.write_beam_file(s, outdir / BEAM_FILE)
            macro_name = GENERATED_MACRO
            (outdir / macro_name).write_text(build_macro(cfg, beam_file=BEAM_FILE))
        else:
            macro_name = GENERATED_MACRO
            (outdir / macro_name).write_text(build_macro(cfg))

        env = {}
        if self.celer_disable(cfg):
            env["CELER_DISABLE"] = "1"
        if cfg.geant4.get("physics_list"):
            # read by g4sim at start-up (a list must exist before the macro runs)
            env["GDMLTP_PHYSICS_LIST"] = str(cfg.geant4["physics_list"])

        return Prepared(argv=[macro_name],
                        image=image or self.image_for(cfg),
                        env=env, output="output.root")
