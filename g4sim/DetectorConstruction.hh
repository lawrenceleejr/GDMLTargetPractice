#ifndef DetectorConstruction_h
#define DetectorConstruction_h 1

#include "G4VUserDetectorConstruction.hh"
#include "G4GDMLParser.hh"
#include "G4VPhysicalVolume.hh"
#include "G4MagneticField.hh"
#include "G4ThreeVector.hh"

class DetectorMessenger;   // Forward declaration

class DetectorConstruction : public G4VUserDetectorConstruction {
public:
    std::vector<G4LogicalVolume*> fTargetVolumes;
    const std::vector<G4LogicalVolume*>& GetTargetVolumes() const
{
    return fTargetVolumes;
}
    DetectorConstruction();
    virtual ~DetectorConstruction();

    virtual G4VPhysicalVolume* Construct();
    
    void ConstructSDandField() override;
    // Adding this line to allow worker threads to bias neutrino interactions

    void ReadGDML(const G4String& filename);
    G4Region* GetTargetRegion() const { return fTargetRegion; }
    void SetGlobalField(const G4ThreeVector& fieldValue);
    /// A finite solenoid's field over the whole geometry (SolenoidField.hh).
    void SetSolenoid(G4double b0, G4double radius, G4double halfLength);
    /// Attach a field to ONE logical volume (and its daughters): "quad" takes a
    /// gradient [T/m] (G4QuadrupoleMagField, axis = global z), "dipole" a
    /// uniform field Bx By Bz [T]. Used for e.g. final-focus magnet apertures.
    void SetVolumeField(const G4String& volume, const G4String& kind,
                        const std::vector<G4double>& values);
    /// Give some logical volumes their own production cut (range), e.g. 10 um
    /// in a sensor and the shield's skin next to it, the default elsewhere.
    void SetRegionCut(G4double cut, const std::vector<G4String>& volumes);

private:
    G4GDMLParser       fParser;
    G4VPhysicalVolume* fWorld = nullptr;
    G4Region* fTargetRegion = nullptr;
    DetectorMessenger* fMessenger;
    G4MagneticField*   fGlobalField = nullptr;
    G4LogicalVolume* fWorldLogical = nullptr;
};

#endif
