#ifndef ROULETTESTACKING_H
#define ROULETTESTACKING_H

#include "G4UserStackingAction.hh"
#include "G4Track.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NavigationHistory.hh"
#include "G4VPhysicalVolume.hh"
#include "G4VSolid.hh"
#include "CLHEP/Units/SystemOfUnits.h"
#include "Randomize.hh"
#include "RunAction.hh"
#include <cstdlib>

/// Russian roulette in electromagnetic showers (/analysis/roulette E p z d).
///
/// The first time a shower branch falls below E (a secondary e+-/gamma created
/// under it by a parent that has not played yet), it survives with probability p
/// and then carries weight 1/p, which Geant4 hands on to all its descendants.
/// Expectation values are unchanged; a TeV shower costs ~p of the full time.
/// It is played only where a soft particle has little chance to matter: born at
/// |z| > z, or more than d inside dense material (z = 0: everywhere).
/// Only the weighted records may be used: `weight` in the lineage leaks file.
class RouletteStacking : public G4UserStackingAction {
public:
    explicit RouletteStacking(RunAction* run) : fRun(run) {}

    G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override
    {
        const double p = fRun->RouletteProbability();
        if (p <= 0 || p >= 1 || track->GetParentID() == 0) return fUrgent;
        if (track->GetWeight() != 1.0 || track->GetKineticEnergy() >= fRun->RouletteEnergy()) return fUrgent;
        const int pdg = std::abs(track->GetDefinition()->GetPDGEncoding());
        if (pdg != 11 && pdg != 22) return fUrgent;
        if (!Remote(track)) return fUrgent;
        if (G4UniformRand() < p) {
            const_cast<G4Track*>(track)->SetWeight(1.0 / p);
            return fUrgent;
        }
        if (fRun->GetLineageWriter()->Enabled()) fRun->GetLineageWriter()->Dropped(track->GetParentID());
        return fKill;
    }

private:
    bool Remote(const G4Track* track) const
    {
        const G4ThreeVector& x = track->GetPosition();
        if (std::abs(x.z()) >= fRun->RouletteZ()) return true;
        const double d = fRun->RouletteDepth();
        if (d <= 0 || !track->GetTouchableHandle()) return false;
        const G4VPhysicalVolume* pv = track->GetTouchableHandle()->GetVolume();
        if (!pv || pv->GetLogicalVolume()->GetMaterial()->GetDensity() < 10 * CLHEP::g / CLHEP::cm3) return false;
        const G4ThreeVector local = track->GetTouchableHandle()->GetHistory()->GetTopTransform().TransformPoint(x);
        return pv->GetLogicalVolume()->GetSolid()->DistanceToOut(local) > d;
    }

    RunAction* fRun;
};

#endif
