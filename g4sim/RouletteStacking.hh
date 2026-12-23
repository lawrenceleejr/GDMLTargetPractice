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
#include <algorithm>
#include <cstdlib>

/// Thinning of electromagnetic showers (/analysis/roulette E0 p z d E1 p1), as in
/// air-shower codes, with exact weights.
///
/// A secondary e+-/gamma of kinetic energy E < E0 should carry the weight
/// w(E) = min(E0/E, 1/p). If it inherited less, it survives with probability
/// (inherited weight)/w(E) and then carries w(E), which Geant4 hands on to its
/// descendants. Expectation values are unchanged, and a TeV shower costs about
/// as much as its few branches above E0. It is played only where a soft
/// particle has little chance to matter: born at |z| > z, or more than d inside
/// dense material (z = 0: everywhere). Elsewhere E1 and p1 (milder) apply.
/// Only the weighted records may be used: `weight` in the lineage leaks file.
class RouletteStacking : public G4UserStackingAction {
public:
    explicit RouletteStacking(RunAction* run) : fRun(run) {}

    G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override
    {
        if (fRun->RouletteProbability() <= 0 || track->GetParentID() == 0) return fUrgent;
        const int pdg = std::abs(track->GetDefinition()->GetPDGEncoding());
        if (pdg != 11 && pdg != 22) return fUrgent;
        const double e = std::max(track->GetKineticEnergy(), 1e-9);
        const double weight = track->GetWeight();
        auto target = std::min(fRun->RouletteEnergy() / e, 1.0 / fRun->RouletteProbability());
        if (weight >= target) return fUrgent;
        if (!Remote(track)) {
            const double p1 = fRun->RouletteNearProbability();
            target = p1 > 0 ? std::min(fRun->RouletteNearEnergy() / e, 1.0 / p1) : 0.0;
            if (weight >= target) return fUrgent;
        }
        if (G4UniformRand() * target < weight) {
            const_cast<G4Track*>(track)->SetWeight(target);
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
