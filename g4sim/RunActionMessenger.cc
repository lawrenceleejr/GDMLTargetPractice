#include "RunActionMessenger.hh"
#include "RunAction.hh"
#include "G4UIcommand.hh"
#include "CLHEP/Units/SystemOfUnits.h"
#include <sstream>

RunActionMessenger::RunActionMessenger(RunAction* runAction)
: fRunAction(runAction)
{
    fNeutrinoModeCmd = new G4UIcmdWithAString("/analysis/neutrinoMode", this);
    fNeutrinoModeCmd->SetGuidance("Emit the nu_* neutrino-interaction branches.");
    fNeutrinoModeCmd->SetGuidance("  auto (default): on when the primary is a neutrino");
    fNeutrinoModeCmd->SetGuidance("  on  : always emit the nu_* branches");
    fNeutrinoModeCmd->SetGuidance("  off : never emit the nu_* branches");
    fNeutrinoModeCmd->SetParameterName("mode", true);
    fNeutrinoModeCmd->SetDefaultValue("auto");
    fNeutrinoModeCmd->SetCandidates("auto on off");
    // Must be applied before /run/beamOn (branches are booked at run start).
    fNeutrinoModeCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    // --- HepMC3 export of the particles leaving a volume --------------------
    // The scoring-plane / phase-space file: g4sim already READS HepMC3 with
    // /gun/hepmcFile, so this closes the loop for staged simulation and for any
    // downstream tool that speaks HepMC3.
    fExitHepMCCmd = new G4UIcmdWithAString("/analysis/exitHepMC", this);
    fExitHepMCCmd->SetGuidance("Write particles LEAVING a volume to this HepMC3 file.");
    fExitHepMCCmd->SetGuidance("  One GenEvent per event; one vertex per crossing,");
    fExitHepMCCmd->SetGuidance("  at the point and time the particle crossed.");
    fExitHepMCCmd->SetGuidance("  Empty string disables the export (the default).");
    fExitHepMCCmd->SetParameterName("file", true);
    fExitHepMCCmd->SetDefaultValue("");
    fExitHepMCCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitVolumeCmd = new G4UIcmdWithAString("/analysis/exitVolume", this);
    fExitVolumeCmd->SetGuidance("Physical volume whose exit surface is recorded.");
    fExitVolumeCmd->SetGuidance("  Default 'World': everything escaping the simulation.");
    fExitVolumeCmd->SetParameterName("volume", true);
    fExitVolumeCmd->SetDefaultValue("World");
    fExitVolumeCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitMinKECmd = new G4UIcmdWithADoubleAndUnit("/analysis/exitMinKE", this);
    fExitMinKECmd->SetGuidance("Skip crossings below this kinetic energy.");
    fExitMinKECmd->SetGuidance("  A shower exit surface is dominated by soft photons;");
    fExitMinKECmd->SetGuidance("  a cut keeps the file to the particles worth carrying.");
    fExitMinKECmd->SetParameterName("ke", true);
    fExitMinKECmd->SetDefaultValue(0.0);
    fExitMinKECmd->SetDefaultUnit("MeV");
    fExitMinKECmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitKillCmd = new G4UIcmdWithABool("/analysis/exitKill", this);
    fExitKillCmd->SetGuidance("Stop tracks at the exit surface once recorded.");
    fExitKillCmd->SetGuidance("  Use for a staged run: the next stage continues from");
    fExitKillCmd->SetGuidance("  this surface, so transporting past it here double counts.");
    fExitKillCmd->SetParameterName("kill", true);
    fExitKillCmd->SetDefaultValue(false);
    fExitKillCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitEnterCmd = new G4UIcmdWithABool("/analysis/exitEnter", this);
    fExitEnterCmd->SetGuidance("Record tracks ENTERING the exit volume instead of leaving it.");
    fExitEnterCmd->SetGuidance("  e.g. the flux from a shield into a detector envelope;");
    fExitEnterCmd->SetGuidance("  with /analysis/exitKill each track is counted once.");
    fExitEnterCmd->SetParameterName("enter", true);
    fExitEnterCmd->SetDefaultValue(true);
    fExitEnterCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitKillFirstCmd = new G4UIcmdWithABool("/analysis/exitKillFirstOnly", this);
    fExitKillFirstCmd->SetGuidance("With exitKill: stop tracks only at the FIRST exit volume;");
    fExitKillFirstCmd->SetGuidance("  the others are scoring planes, recorded and passed through.");
    fExitKillFirstCmd->SetParameterName("on", true);
    fExitKillFirstCmd->SetDefaultValue(true);
    fExitKillFirstCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitPdgSecCmd = new G4UIcmdWithAString("/analysis/exitPdgSecondary", this);
    fExitPdgSecCmd->SetGuidance("PDG codes (comma separated) recorded at the 2nd..n-th exit");
    fExitPdgSecCmd->SetGuidance("  volumes, e.g. 13,-13; empty = all particles.");
    fExitPdgSecCmd->SetParameterName("pdgs", true);
    fExitPdgSecCmd->SetDefaultValue("");
    fExitPdgSecCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fExitInfoCmd = new G4UIcmdWithAString("/analysis/exitInfo", this);
    fExitInfoCmd->SetGuidance("CSV of provenance for each recorded crossing: creator process,");
    fExitInfoCmd->SetGuidance("  creation vertex, energy and volume, and the volume left.");
    fExitInfoCmd->SetParameterName("file", true);
    fExitInfoCmd->SetDefaultValue("");
    fExitInfoCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fLineageCmd = new G4UIcmdWithAString("/analysis/lineage", this);
    fLineageCmd->SetGuidance("CSV of the full step history of every track recorded at the first");
    fLineageCmd->SetGuidance("  exit volume and of all its ancestors (<name>_leaks.csv: the crossings).");
    fLineageCmd->SetParameterName("file", true);
    fLineageCmd->SetDefaultValue("");
    fLineageCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fLineagePdgCmd = new G4UIcmdWithAString("/analysis/lineagePdg", this);
    fLineagePdgCmd->SetGuidance("PDG codes (comma separated) of the crossings to trace back; empty = all.");
    fLineagePdgCmd->SetParameterName("pdgs", true);
    fLineagePdgCmd->SetDefaultValue("");
    fLineagePdgCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fLineageTimeCmd = new G4UIcmdWithADoubleAndUnit("/analysis/lineageMaxTime", this);
    fLineageTimeCmd->SetGuidance("Do not trace crossings later than this global time (0: all).");
    fLineageTimeCmd->SetParameterName("t", true);
    fLineageTimeCmd->SetDefaultValue(0.0);
    fLineageTimeCmd->SetDefaultUnit("ns");
    fLineageTimeCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fRouletteCmd = new G4UIcmdWithAString("/analysis/roulette", this);
    fRouletteCmd->SetGuidance("Weighted thinning of EM showers: <E0 MeV> <p> <z cm> <d cm> [E1 p1]. A secondary");
    fRouletteCmd->SetGuidance("  e+-/gamma of energy E < E0, born at |z| > z or deeper than d in dense");
    fRouletteCmd->SetGuidance("  material, is kept so that it carries weight min(E0/E, 1/p); elsewhere E1, p1. Use the");
    fRouletteCmd->SetGuidance("  weighted lineage leaks, not the ntuple's sums.");
    fRouletteCmd->SetParameterName("E p z d E1 p1", false);
    fRouletteCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fKillAfterCmd = new G4UIcmdWithADoubleAndUnit("/analysis/killAfter", this);
    fKillAfterCmd->SetGuidance("Stop every track later than this global time (0: never). With a _HP");
    fKillAfterCmd->SetGuidance("  physics list this skips the slow neutrons, most of the running time,");
    fKillAfterCmd->SetGuidance("  when only the prompt particles are scored.");
    fKillAfterCmd->SetParameterName("t", true);
    fKillAfterCmd->SetDefaultValue(0.0);
    fKillAfterCmd->SetDefaultUnit("ns");
    fKillAfterCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fSensorVolumesCmd = new G4UIcmdWithAString("/analysis/sensorVolumes", this);
    fSensorVolumesCmd->SetGuidance("Logical volumes (comma separated) whose energy deposits are");
    fSensorVolumesCmd->SetGuidance("  written per track, e.g. thin silicon layers; empty = off.");
    fSensorVolumesCmd->SetParameterName("volumes", true);
    fSensorVolumesCmd->SetDefaultValue("");
    fSensorVolumesCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fSensorFileCmd = new G4UIcmdWithAString("/analysis/sensorFile", this);
    fSensorFileCmd->SetGuidance("CSV file for the sensor deposits (default sensors.csv).");
    fSensorFileCmd->SetParameterName("file", false);
    fSensorFileCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fRecordStepsCmd = new G4UIcmdWithABool("/analysis/recordSteps", this);
    fRecordStepsCmd->SetGuidance("Fill the per-step step_* vectors (default true).");
    fRecordStepsCmd->SetGuidance("  Turn off for TeV showers: ~1e7 steps per event.");
    fRecordStepsCmd->SetParameterName("on", true);
    fRecordStepsCmd->SetDefaultValue(true);
    fRecordStepsCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fRecordTracksCmd = new G4UIcmdWithABool("/analysis/recordTracks", this);
    fRecordTracksCmd->SetGuidance("Fill the per-track trk_* vectors (default true).");
    fRecordTracksCmd->SetParameterName("on", true);
    fRecordTracksCmd->SetDefaultValue(true);
    fRecordTracksCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

}

RunActionMessenger::~RunActionMessenger()
{
    delete fNeutrinoModeCmd;
    delete fExitHepMCCmd;
    delete fExitVolumeCmd;
    delete fExitMinKECmd;
    delete fExitKillCmd;
    delete fExitEnterCmd;
    delete fExitKillFirstCmd;
    delete fExitPdgSecCmd;
    delete fExitInfoCmd;
    delete fLineageCmd;
    delete fLineagePdgCmd;
    delete fLineageTimeCmd;
    delete fKillAfterCmd;
    delete fRouletteCmd;
    delete fSensorVolumesCmd;
    delete fSensorFileCmd;
    delete fRecordStepsCmd;
    delete fRecordTracksCmd;
}

void RunActionMessenger::SetNewValue(G4UIcommand* cmd, G4String val)
{
    if (cmd == fNeutrinoModeCmd) {
        if (val == "on")        fRunAction->SetNeutrinoMode(RunAction::NuMode::kOn);
        else if (val == "off")  fRunAction->SetNeutrinoMode(RunAction::NuMode::kOff);
        else                    fRunAction->SetNeutrinoMode(RunAction::NuMode::kAuto);
    } else if (cmd == fExitHepMCCmd) {
        fRunAction->GetExitWriter()->SetFile(val);
    } else if (cmd == fExitVolumeCmd) {
        fRunAction->GetExitWriter()->SetVolume(val);
    } else if (cmd == fExitMinKECmd) {
        fRunAction->GetExitWriter()->SetMinKineticEnergy(
            fExitMinKECmd->GetNewDoubleValue(val));
    } else if (cmd == fExitKillCmd) {
        fRunAction->GetExitWriter()->SetKillAtBoundary(
            fExitKillCmd->GetNewBoolValue(val));
    } else if (cmd == fExitEnterCmd) {
        fRunAction->GetExitWriter()->SetRecordEntering(
            fExitEnterCmd->GetNewBoolValue(val));
    } else if (cmd == fExitKillFirstCmd) {
        fRunAction->GetExitWriter()->SetKillFirstOnly(fExitKillFirstCmd->GetNewBoolValue(val));
    } else if (cmd == fExitPdgSecCmd) {
        fRunAction->GetExitWriter()->SetSecondaryPdgs(val);
    } else if (cmd == fExitInfoCmd) {
        fRunAction->GetExitWriter()->SetInfoFile(val);
    } else if (cmd == fKillAfterCmd) {
        fRunAction->SetKillAfter(fKillAfterCmd->GetNewDoubleValue(val));
    } else if (cmd == fRouletteCmd) {
        std::istringstream in(val);
        double e = 0, p = 0, z = 0, d = 0, e1 = 0, p1 = 0;
        in >> e >> p >> z >> d >> e1 >> p1;
        fRunAction->SetRoulette(e * CLHEP::MeV, p, z * CLHEP::cm, d * CLHEP::cm, e1 * CLHEP::MeV, p1);
    } else if (cmd == fLineageCmd) {
        fRunAction->GetLineageWriter()->SetFile(val);
    } else if (cmd == fLineagePdgCmd) {
        fRunAction->GetLineageWriter()->SetPdgs(val);
    } else if (cmd == fLineageTimeCmd) {
        fRunAction->GetLineageWriter()->SetMaxTime(fLineageTimeCmd->GetNewDoubleValue(val));
    } else if (cmd == fSensorVolumesCmd) {
        fRunAction->GetSensorWriter()->SetVolumes(val);
    } else if (cmd == fSensorFileCmd) {
        fRunAction->GetSensorWriter()->SetFile(val);
    } else if (cmd == fRecordStepsCmd) {
        fRunAction->SetRecordSteps(fRecordStepsCmd->GetNewBoolValue(val));
    } else if (cmd == fRecordTracksCmd) {
        fRunAction->SetRecordTracks(fRecordTracksCmd->GetNewBoolValue(val));
    }
}
