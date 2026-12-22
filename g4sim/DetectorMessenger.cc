#include "DetectorMessenger.hh"
#include "DetectorConstruction.hh"
#include "Biasing.hh"
#include "G4LogicalVolumeStore.hh"
#include "G4VBiasingOperator.hh"
#include "G4Material.hh"
#include "G4SystemOfUnits.hh"
#include <sstream>

DetectorMessenger::DetectorMessenger(DetectorConstruction* det)
: fDetector(det)
{
    fReadGDMLCmd =
      new G4UIcmdWithAString("/detector/readGDML", this);

    fReadGDMLCmd->SetGuidance("Load GDML geometry file");
    fReadGDMLCmd->SetParameterName("filename", false);

    fGlobalFieldCmd =
      new G4UIcmdWith3VectorAndUnit("/detector/setGlobalField", this);

    fGlobalFieldCmd->SetGuidance("Set a uniform magnetic field over the whole geometry");
    fGlobalFieldCmd->SetGuidance("(e.g. a capture solenoid along z). Zero vector disables it.");
    fGlobalFieldCmd->SetParameterName("Bx", "By", "Bz", false);
    fGlobalFieldCmd->SetUnitCategory("Magnetic flux density");
    fGlobalFieldCmd->SetDefaultUnit("tesla");

    fSolenoidCmd = new G4UIcmdWithAString("/detector/solenoid", this);
    fSolenoidCmd->SetGuidance("Field of a finite solenoid (no iron) about z, centred at the origin:");
    fSolenoidCmd->SetGuidance("  <tesla at the centre> <coil radius m> <half length m>");
    fSolenoidCmd->SetParameterName("spec", false);
    fSolenoidCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    // Field on one logical volume (string parsed by SetVolumeField):
    //   /detector/volumeField Q1 quad 250          -> 250 T/m quadrupole
    //   /detector/volumeField D1 dipole 0 2 0      -> uniform (0,2,0) T
    fVolumeFieldCmd = new G4UIcmdWithAString("/detector/volumeField", this);
    fVolumeFieldCmd->SetGuidance("Attach a field to one logical volume (and its daughters).");
    fVolumeFieldCmd->SetGuidance("  <volume> quad <gradient T/m>   (axis = global z, B=(G y, G x, 0))");
    fVolumeFieldCmd->SetGuidance("  <volume> dipole <Bx> <By> <Bz> (tesla)");
    fVolumeFieldCmd->SetParameterName("spec", false);
    fVolumeFieldCmd->AvailableForStates(G4State_PreInit, G4State_Idle);

    fRegionCutCmd = new G4UIcmdWithAString("/detector/regionCut", this);
    fRegionCutCmd->SetGuidance("Production cut (range) of some logical volumes only:");
    fRegionCutCmd->SetGuidance("  <cut in um> <volume> [<volume> ...]   (after /run/initialize)");
    fRegionCutCmd->SetParameterName("spec", false);
    fRegionCutCmd->AvailableForStates(G4State_Idle);
}

DetectorMessenger::~DetectorMessenger()
{
    delete fReadGDMLCmd;
    delete fGlobalFieldCmd;
    delete fVolumeFieldCmd;
    delete fSolenoidCmd;
    delete fRegionCutCmd;
}

void DetectorMessenger::SetNewValue(G4UIcommand* cmd, G4String val)
{
    if (cmd == fReadGDMLCmd) {
        fDetector->ReadGDML(val);
    } else if (cmd == fGlobalFieldCmd) {
        fDetector->SetGlobalField(fGlobalFieldCmd->GetNew3VectorValue(val));
    } else if (cmd == fSolenoidCmd) {
        std::istringstream in(val);
        G4double b0 = 0, radius = 0, half = 0;
        in >> b0 >> radius >> half;
        if (radius <= 0 || half <= 0)
            G4Exception("DetectorMessenger::SetNewValue", "BadSolenoid", FatalException,
                        "usage: /detector/solenoid <T> <coil radius m> <half length m>");
        fDetector->SetSolenoid(b0 * tesla, radius * m, half * m);
    } else if (cmd == fVolumeFieldCmd) {
        std::istringstream in(val);
        G4String volume, kind;
        in >> volume >> kind;
        std::vector<G4double> values;
        G4double v;
        while (in >> v) values.push_back(v);
        fDetector->SetVolumeField(volume, kind, values);
    } else if (cmd == fRegionCutCmd) {
        std::istringstream in(val);
        G4double cut = 0;
        in >> cut;
        std::vector<G4String> volumes;
        G4String name;
        while (in >> name) volumes.push_back(name);
        if (cut <= 0 || volumes.empty())
            G4Exception("DetectorMessenger::SetNewValue", "BadCut", FatalException,
                        "usage: /detector/regionCut <cut in um> <volume> [<volume> ...]");
        fDetector->SetRegionCut(cut * um, volumes);
    }
}

void DetectorConstruction::ConstructSDandField()
{
    // This is called by EVERY worker thread!
    auto biasOp = new Biasing("NuBias");
    auto lvStore = G4LogicalVolumeStore::GetInstance();

    //G4cout << "\n=== Attaching Biasing Operator on Worker Thread ===" << G4endl;
    for (auto lv : *lvStore)
    {
        // Skip World volume
        if (lv == fWorldLogical) continue;

        // Skip Air, Vacuum, or Galactic volumes (not interested in interactions there)
        // Can also add other materials we don't want to bias in
        if (lv->GetMaterial()) {
            G4String matName = lv->GetMaterial()->GetName();
            if (matName.find("Air") != std::string::npos || 
                matName.find("Vacuum") != std::string::npos ||
                matName.find("vacuum") != std::string::npos ||
                matName.find("Galactic") != std::string::npos) {
                continue; 
            }
        }

        // Attach the biasing operator to all remaining detector components
        if (G4VBiasingOperator::GetBiasingOperator(lv) == nullptr) 
        { 
            biasOp->AttachTo(lv);
            // Optional: comment out this G4cout if it prints too many lines
            // G4cout << ">>> Biasing attached to: " << lv->GetName() << G4endl;
        }
    }
}
