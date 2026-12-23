#include "G4NeutrinoE.hh"
#include "G4AntiNeutrinoE.hh"
#include "G4NeutrinoMu.hh"
#include "G4AntiNeutrinoMu.hh"
#include "G4NeutrinoTau.hh"
#include "G4AntiNeutrinoTau.hh"
#include "G4RunManager.hh"
#include "G4ScoringManager.hh"
#include "G4UImanager.hh"
#include "G4VisExecutive.hh"
#include "G4UIExecutive.hh"
#include "G4PhysListFactory.hh"

#include "BSMPhysics.hh"
#include "RouletteStacking.hh"
#include "Biasing.hh"
#include "BiasingMessenger.hh"
#include "DetectorConstruction.hh"
#include "PrimaryGenerator.hh"
#include "RunAction.hh"
#include "PrimaryGeneratorMessenger.hh"
#include "EventAction.hh"
#include "G4NeutrinoPhysics.hh"
#include "G4PhysListFactory.hh"
#include "G4VModularPhysicsList.hh"
#include "SteppingAction.hh"
#include "SplitNeutrinoPhysics.hh"
#include "G4GenericBiasingPhysics.hh"
#include "G4BiasingProcessInterface.hh"
#include "MyExceptionHandler.hh"
#include "G4EmExtraPhysics.hh"
#include "G4ParticleTable.hh"
#include <cstdlib>
#include <string>

#ifdef USE_CELERITAS
#include <CeleritasG4.hh>

namespace {
celeritas::SetupOptions MakeCeleritasOptions()
{
    celeritas::SetupOptions opts;
    // Track-slot counts sized for CPU offload; increase for GPU execution
    opts.max_num_tracks = 2024;
    opts.initializer_capacity = 2024 * 128;
    // Celeritas does not support the standalone Coulomb scattering process
    opts.ignore_processes = {"CoulombScat"};
    // Uniform zero magnetic field (this application defines no field)
    opts.make_along_step = celeritas::UniformAlongStepFactory();
    // This application registers no Geant4 sensitive detectors, so disable
    // Celeritas hit reconstruction (it errors at setup if none are found)
    opts.sd.enabled = false;
    return opts;
}
}  // namespace
#endif


int main(int argc, char** argv) {

  G4PhysListFactory factory;
       auto available = factory.AvailablePhysLists();
   for (auto& name : available) {
      std::cout << name << std::endl;
    }

  // Create the run manager
    G4RunManager* runManager = new G4RunManager;
    // Enables the /score/ command-based scoring meshes (e.g. an energy
    // deposition map; gdmltp's geant4.edep_mesh). Costs nothing unless a
    // mesh is defined.
    G4ScoringManager::GetScoringManager();

    auto detector = new DetectorConstruction();
    runManager->SetUserInitialization(detector);

    // Reference physics list: FTFP_BERT unless GDMLTP_PHYSICS_LIST names another
    // (e.g. FTFP_BERT_HP or QGSP_BIC_HP for high-precision neutron transport
    // below 20 MeV). Read here because a list must exist before any macro runs.
    std::string listName = "FTFP_BERT";
    if (const char* env = std::getenv("GDMLTP_PHYSICS_LIST")) {
        if (*env) listName = env;
    }
    if (!factory.IsReferencePhysList(listName)) {
        G4cerr << "g4sim: GDMLTP_PHYSICS_LIST=" << listName
               << " is not a Geant4 reference physics list" << G4endl;
        return 2;
    }
    G4cout << "g4sim: physics list " << listName << G4endl;
    G4VModularPhysicsList* physics = factory.GetReferencePhysList(listName);

    //auto* nuPhysics = new G4NeutrinoPhysics();
    //physics->RegisterPhysics(nuPhysics);
    // User-defined long-lived particles (/bsm/define, /bsm/channel in PreInit);
    // registered LAST so every standard particle exists when it constructs.

    // Neutrino Biasing section
    physics->RegisterPhysics(new G4NeutrinoPhysics());
    physics->RegisterPhysics(new SplitNeutrinoPhysics());
    auto biasing = new G4GenericBiasingPhysics();

    // name all of the particles (neutrinos) we want to bias
    std::vector<G4String> particlesToBias = {
        "nu_tau", "anti_nu_tau", "nu_mu", "anti_nu_mu", "nu_e", "anti_nu_e"
    };
    for (const auto& particle : particlesToBias) {
        biasing->PhysicsBias(particle, BiasingConfig::ProcessNames);
        // automatically applies biasings we set to neutrinos in our list
    }

    physics->RegisterPhysics(biasing);

    physics->RegisterPhysics(new BSMPhysics());
    auto* bsmMessenger = new BSMMessenger();
    (void)bsmMessenger;   // owned for the program lifetime (macro-driven)
    //auto* nuBiasMessenger = new NeutrinoBiasMessenger(nuPhysics);

#ifdef USE_CELERITAS
    auto& celerIntegration = celeritas::TrackingManagerIntegration::Instance();
    physics->RegisterPhysics(
        new celeritas::TrackingManagerConstructor(&celerIntegration));
    celerIntegration.SetOptions(MakeCeleritasOptions());
    G4cout << "Celeritas offload enabled: e-/e+/gamma tracks are handed to "
              "Celeritas for transport.\n"
              "Set CELER_DISABLE=1 in the environment to disable the offload "
              "at runtime." << G4endl;
#endif
    runManager->SetUserInitialization(physics);
    new MyExceptionHandler();
     auto runAction = new RunAction();
    runManager->SetUserAction(runAction);

     auto eventAction = new EventAction(runAction);
    runManager->SetUserAction(eventAction);

     auto primary = new PrimaryGenerator(runAction);
     runManager->SetUserAction(primary);
     runAction->SetGenerator(primary);   // lets RunAction auto-detect neutrino primaries

     runManager->SetUserAction(new SteppingAction(eventAction, runAction));
     runManager->SetUserAction(new RouletteStacking(runAction));

    // UI / macro execution
    G4UImanager* uiManager = G4UImanager::GetUIpointer();

    G4int macroStatus = 0;
    if (argc == 2) {
        // Propagate macro failure to the exit code: a command error aborts the
        // batch ("Batch is interrupted"), and silently returning 0 here made
        // broken macros look like successful runs (in CI and for users).
        // Commands deliberately guarded with /control/suppressAbortion still
        // succeed; anything else that fails now fails loudly.
        macroStatus = uiManager->ApplyCommand("/control/execute " + std::string(argv[1]));
        if (macroStatus != 0) {
            G4cerr << "g4sim: macro '" << argv[1] << "' failed (G4 command status "
                   << macroStatus << ")" << G4endl;
        }
    }

    // Cleanup
    delete runManager;

    return macroStatus == 0 ? 0 : 1;
}
