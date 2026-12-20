#include "RunActionMessenger.hh"
#include "RunAction.hh"
#include "G4UIcommand.hh"
#include "G4UIparameter.hh"
#include "G4SystemOfUnits.hh"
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

    // /run/deepKill <E> <safety> <density>: e+-/gamma with kinetic energy
    // below E, at least `safety` from every boundary (navigator safety, a lower
    // bound), in material denser than `density`, stop and deposit locally.
    fDeepKillCmd = new G4UIcommand("/analysis/deepKill", this);
    fDeepKillCmd->SetGuidance("Stop low-energy e+-/gamma deep inside dense absorbers.");
    fDeepKillCmd->SetGuidance("  <E MeV> <safety mm> <min density g/cm3>; E = 0 disables.");
    fDeepKillCmd->SetGuidance("  Energy is deposited locally (counted in totalEdep).");
    auto* pE = new G4UIparameter("E", 'd', false);
    auto* pS = new G4UIparameter("safety", 'd', false);
    auto* pD = new G4UIparameter("density", 'd', true);
    pD->SetDefaultValue(10.0);
    fDeepKillCmd->SetParameter(pE);
    fDeepKillCmd->SetParameter(pS);
    fDeepKillCmd->SetParameter(pD);
    fDeepKillCmd->AvailableForStates(G4State_PreInit, G4State_Idle);
}

RunActionMessenger::~RunActionMessenger()
{
    delete fNeutrinoModeCmd;
    delete fExitHepMCCmd;
    delete fExitVolumeCmd;
    delete fExitMinKECmd;
    delete fExitKillCmd;
    delete fExitEnterCmd;
    delete fRecordStepsCmd;
    delete fRecordTracksCmd;
    delete fDeepKillCmd;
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
    } else if (cmd == fRecordStepsCmd) {
        fRunAction->SetRecordSteps(fRecordStepsCmd->GetNewBoolValue(val));
    } else if (cmd == fRecordTracksCmd) {
        fRunAction->SetRecordTracks(fRecordTracksCmd->GetNewBoolValue(val));
    } else if (cmd == fDeepKillCmd) {
        std::istringstream in(val);
        double e = 0, s = 0, d = 10.0;
        in >> e >> s >> d;
        fRunAction->SetDeepKill(e * CLHEP::MeV, s * CLHEP::mm, d * CLHEP::g / CLHEP::cm3);
        G4cout << "Deep kill: e+-/gamma below " << e << " MeV, >" << s
               << " mm from any boundary, density >" << d << " g/cm3" << G4endl;
    }
}
