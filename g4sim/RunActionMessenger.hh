#ifndef RUNACTIONMESSENGER_H
#define RUNACTIONMESSENGER_H

#include "G4UImessenger.hh"
#include "G4UIcmdWithAString.hh"
#include "G4UIcmdWithADoubleAndUnit.hh"
#include "G4UIcmdWithABool.hh"

class RunAction;

// Controls analysis/output options for the run.
class RunActionMessenger : public G4UImessenger {
public:
    RunActionMessenger(RunAction*);
    ~RunActionMessenger() override;

    void SetNewValue(G4UIcommand*, G4String) override;

private:
    RunAction* fRunAction;
    G4UIcmdWithAString* fNeutrinoModeCmd;
    // Optional HepMC3 export of particles leaving a volume (ExitWriter).
    G4UIcmdWithAString* fExitHepMCCmd;
    G4UIcmdWithAString* fExitVolumeCmd;
    G4UIcmdWithADoubleAndUnit* fExitMinKECmd;
    G4UIcmdWithABool* fExitKillCmd;
    G4UIcmdWithABool* fExitEnterCmd;
    G4UIcmdWithABool* fExitKillFirstCmd;
    G4UIcmdWithAString* fExitPdgSecCmd;
    G4UIcmdWithAString* fExitInfoCmd;
    // Ancestry of what crosses the first exit volume (LineageWriter).
    G4UIcmdWithAString* fLineageCmd;
    G4UIcmdWithAString* fLineagePdgCmd;
    G4UIcmdWithADoubleAndUnit* fLineageTimeCmd;
    G4UIcmdWithADoubleAndUnit* fKillAfterCmd;
    G4UIcmdWithAString* fRouletteCmd;
    G4UIcmdWithAString* fSensorVolumesCmd = nullptr;
    G4UIcmdWithAString* fSensorFileCmd = nullptr;
    // Per-step / per-track ntuple records (off for very large showers).
    G4UIcmdWithABool* fRecordStepsCmd;
    G4UIcmdWithABool* fRecordTracksCmd;
};

#endif
