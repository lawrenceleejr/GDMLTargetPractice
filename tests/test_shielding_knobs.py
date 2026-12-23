"""Geant4 backend knobs added for shielding / machine studies (studies/maia_nozzle):
record toggles, entering-track export, synchrotron radiation, per-volume
magnet fields, production cuts, raw commands and HepMC3 primaries."""
import sys
from pathlib import Path

import pytest

from gdmltp import config
from gdmltp.backends import geant4


def _cfg(**g4):
    return config.RunConfig(gdml="n.gdml", geant4=g4,
                            run=config.RunSettings(events=10, seed=1))


def _lines(mac):
    return mac.strip().splitlines()


def test_synchrotron_and_pre_init_precede_initialize():
    mac = _lines(geant4.build_macro(_cfg(synchrotron=True, pre_init=["/foo/bar 1"])))
    init = mac.index("/run/initialize")
    assert mac.index("/physics_lists/em/SyncRadiation true") < init
    assert mac.index("/foo/bar 1") < init


def test_post_init_knobs():
    mac = geant4.build_macro(_cfg(
        record_steps=False, record_tracks=False, cuts="1 mm",
        volume_fields=[{"volume": "Q1", "quad": 115.8},
                       {"volume": "D1", "dipole": "0 2 0"}],
        commands=["/tracking/verbose 0"]))
    lines = _lines(mac)
    assert "/analysis/recordSteps false" in lines
    assert "/analysis/recordTracks false" in lines
    assert "/run/setCut 1 mm" in lines
    assert "/detector/volumeField Q1 quad 115.8" in lines
    assert "/detector/volumeField D1 dipole 0 2 0" in lines
    assert lines.index("/tracking/verbose 0") < lines.index("/run/beamOn 10")
    assert lines.index("/run/initialize") < lines.index("/detector/volumeField Q1 quad 115.8")


def test_exit_enter_emitted():
    mac = geant4.build_macro(_cfg(exit_hepmc="leak.hepmc", exit_volume="Detector",
                                  exit_enter=True, exit_kill=True))
    assert "/analysis/exitEnter true" in mac
    assert "/analysis/exitVolume Detector" in mac


def test_hepmc_input_replaces_gun_block():
    mac = geant4.build_macro(_cfg(hepmc_input="some/dir/source.hepmc"))
    assert "/gun/hepmcFile source.hepmc" in mac
    assert "/gun/energy" not in mac
    assert mac.strip().endswith("/run/beamOn 10")


@pytest.mark.parametrize("g4, msg", [
    ({"record_steps": "no"}, "record_steps"),
    ({"pre_init": "/a/b"}, "pre_init"),
    ({"volume_fields": [{"volume": "Q1"}]}, "volume_fields"),
    ({"volume_fields": [{"volume": "Q1", "quad": 1, "dipole": "0 1 0"}]}, "volume_fields"),
    ({"hepmc_input": ""}, "hepmc_input"),
    ({"exit_enter": True}, "exit_hepmc"),
    ({"exit_hepmc": "x.hepmc", "exit_enter": True}, "exit_volume"),
])
def test_validation_errors(g4, msg):
    with pytest.raises(config.ConfigError, match=msg):
        config.RunConfig(gdml="n.gdml", geant4=g4).validate()


def test_maia_nozzle_reference_reproduces_k4geo():
    """The study's parametric nozzle with default parameters is the k4geo
    Nozzle_10deg_v0 nozzle, z-plane for z-plane."""
    study = Path(__file__).resolve().parents[1] / "studies" / "maia_nozzle"
    sys.path.insert(0, str(study))
    try:
        import nozzle
        assert nozzle.check_reference()
        text = nozzle.gdml(nozzle.Nozzle())
        assert 'name="Detector"' in text and "NozzleW_left_s" in text
    finally:
        sys.path.remove(str(study))


def test_physics_list_goes_to_the_engine_environment(tmp_path):
    from gdmltp.backends.geant4 import Geant4Backend
    (tmp_path / "n.gdml").write_text("<gdml/>")
    cfg = config.RunConfig(gdml=str(tmp_path / "n.gdml"),
                           geant4={"physics_list": "FTFP_BERT_HP"},
                           run=config.RunSettings(events=1, seed=1))
    cfg.validate()
    prep = Geant4Backend().prepare(cfg, tmp_path)
    assert prep.env["GDMLTP_PHYSICS_LIST"] == "FTFP_BERT_HP"


def test_physics_list_validation():
    with pytest.raises(config.ConfigError, match="physics_list"):
        config.RunConfig(gdml="n.gdml", geant4={"physics_list": "FTFP BERT; rm"}).validate()


def test_edep_mesh_defined_after_initialize_and_dumped_after_the_run():
    lines = _lines(geant4.build_macro(_cfg(edep_mesh={"rmax_cm": 30, "n_r": 60},
                                           post_run=["/control/echo done"])))
    init, beam = lines.index("/run/initialize"), lines.index("/run/beamOn 10")
    create = lines.index("/score/create/cylinderMesh edep")
    assert init < create < beam
    assert "/score/mesh/cylinderSize 30 620.0 cm" in lines
    assert "/score/mesh/nBin 60 620 1" in lines
    assert lines.index("/score/dumpQuantityToFile edep eDep edep_mesh.csv") > beam
    assert lines[-1] == "/control/echo done"


def test_edep_mesh_true_and_hepmc_input():
    lines = _lines(geant4.build_macro(_cfg(edep_mesh=True, hepmc_input="s.hepmc")))
    assert lines[-1] == "/score/dumpQuantityToFile edep eDep edep_mesh.csv"
    assert "/score/mesh/nBin 120 620 1" in lines


@pytest.mark.parametrize("m", [{"rmax": 3}, {"n_r": 0}, "yes"])
def test_edep_mesh_validation(m):
    with pytest.raises(config.ConfigError, match="edep_mesh"):
        config.RunConfig(gdml="n.gdml", geant4={"edep_mesh": m}).validate()


def test_edep_mesh_fluence_quantities_and_dumps():
    lines = _lines(geant4.build_macro(_cfg(edep_mesh={"fluence": ["charged", "neutron"]})))
    q = lines.index("/score/quantity/cellFlux chFlux percm2")
    assert lines[q + 1] == "/score/filter/charged chargedFilter"
    n = lines.index("/score/quantity/cellFlux nFlux percm2")
    assert lines[n + 1] == "/score/filter/particle neutronFilter neutron"
    assert n < lines.index("/score/close") < lines.index("/run/beamOn 10")
    assert lines[-2:] == ["/score/dumpQuantityToFile edep chFlux fluence_charged.csv",
                          "/score/dumpQuantityToFile edep nFlux fluence_neutron.csv"]
    with pytest.raises(config.ConfigError, match="edep_mesh"):
        config.RunConfig(gdml="n.gdml", geant4={"edep_mesh": {"fluence": ["muon"]}}).validate()


def test_scoring_planes_pass_tracks_and_filter_pdg():
    mac = _lines(geant4.build_macro(_cfg(
        exit_hepmc="leak.hepmc", exit_volume=["Detector", "TagPlane1"], exit_enter=True,
        exit_kill=True, exit_kill_first_only=True, exit_pdg_secondary=[13, -13])))
    assert "/analysis/exitKillFirstOnly true" in mac
    assert "/analysis/exitPdgSecondary 13,-13" in mac
    assert mac.index("/analysis/exitPdgSecondary 13,-13") < mac.index("/run/beamOn 10")
    for bad in ({"exit_hepmc": "x.hepmc", "exit_volume": "D", "exit_pdg_secondary": "13"},
                {"exit_hepmc": "x.hepmc", "exit_volume": "D", "exit_kill_first_only": "yes"},
                {"exit_kill_first_only": True}):
        with pytest.raises(config.ConfigError):
            config.RunConfig(gdml="n.gdml", geant4=bad).validate()


def test_sensors_and_region_cuts():
    mac = _lines(geant4.build_macro(_cfg(
        region_cuts=[{"volumes": ["Si0", "Skin0"], "cut_um": 10}], sensors=["Si0", "Si1"])))
    init, beam = mac.index("/run/initialize"), mac.index("/run/beamOn 10")
    assert init < mac.index("/detector/regionCut 10.0 Si0 Skin0") < beam
    assert init < mac.index("/analysis/sensorVolumes Si0,Si1") < beam
    assert "/analysis/sensorFile sensors.csv" in mac
    for bad in ({"region_cuts": [{"volumes": "Si0", "cut_um": 10}]},
                {"region_cuts": [{"volumes": ["Si0"], "cut_um": 0}]}, {"sensors": "Si0"}):
        with pytest.raises(config.ConfigError):
            config.RunConfig(gdml="n.gdml", geant4=bad).validate()


def test_solenoid():
    sol = {"tesla": 5, "radius_m": 1.68, "half_length_m": 2.307}
    mac = _lines(geant4.build_macro(_cfg(solenoid=sol)))
    assert mac.index("/run/initialize") < mac.index("/detector/solenoid 5.0 1.68 2.307") \
        < mac.index("/run/beamOn 10")
    for bad in ({"solenoid": {"tesla": 5}}, {"solenoid": dict(sol, radius_m=0)},
                {"solenoid": sol, "field": "0 0 5 tesla"}):
        with pytest.raises(config.ConfigError):
            config.RunConfig(gdml="n.gdml", geant4=bad).validate()


def test_roulette_needs_the_weighted_record():
    ok = dict(exit_hepmc="x.hepmc", exit_volume="D", lineage="l.csv",
              roulette={"below_MeV": 1000, "keep": 0.1})
    assert "/analysis/roulette 1000.0 0.1 0.0 0.0 0.0 0.0" in _lines(geant4.build_macro(_cfg(**ok)))
    for bad in ({**ok, "roulette": {"below_MeV": 1000}}, {**ok, "roulette": {"below_MeV": 1000, "keep": 2}},
                {k: v for k, v in ok.items() if k != "lineage"}):
        with pytest.raises(config.ConfigError):
            config.RunConfig(gdml="n.gdml", geant4=bad).validate()


def test_kill_after():
    mac = _lines(geant4.build_macro(_cfg(kill_after_ns=1050)))
    assert mac.index("/analysis/killAfter 1050.0 ns") < mac.index("/run/beamOn 10")


def test_lineage_of_the_crossings():
    mac = _lines(geant4.build_macro(_cfg(
        exit_hepmc="leak.hepmc", exit_volume="Detector", exit_enter=True, exit_kill=True,
        lineage="lineage.csv", lineage_pdg=[22, 11, -11], lineage_max_ns=600)))
    assert "/analysis/lineage lineage.csv" in mac
    assert "/analysis/lineagePdg 22,11,-11" in mac
    assert "/analysis/lineageMaxTime 600.0 ns" in mac
    for bad in ({"lineage": "l.csv"},
                {"exit_hepmc": "x.hepmc", "exit_volume": "D", "lineage": "l.txt"},
                {"exit_hepmc": "x.hepmc", "exit_volume": "D", "lineage_pdg": [22]}):
        with pytest.raises(config.ConfigError):
            config.RunConfig(gdml="n.gdml", geant4=bad).validate()
