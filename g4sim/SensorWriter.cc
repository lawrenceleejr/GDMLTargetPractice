#include "SensorWriter.hh"

#include "G4LogicalVolume.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4VPhysicalVolume.hh"
#include "G4VProcess.hh"
#include <sstream>

void SensorWriter::SetVolumes(const G4String& list)
{
    fVolumes.clear();
    std::istringstream in(list);
    std::string name;
    while (std::getline(in, name, ','))
        if (!name.empty()) fVolumes.push_back(name);
}

void SensorWriter::BeginRun()
{
    if (!Enabled()) return;
    fWritten = 0;
    fOut.open(fPath);
    if (!fOut)
        G4Exception("SensorWriter::BeginRun", "NoFile", FatalException,
                    ("cannot write " + fPath).c_str());
    fOut << "event,sensor,track,parent,pdg,creator,entered,x0_mm,y0_mm,z0_mm,"
            "x1_mm,y1_mm,z1_mm,t_ns,ke_keV,edep_keV\n";
}

void SensorWriter::EndRun()
{
    if (!Enabled()) return;
    fOut.close();
    G4cout << "SensorWriter: " << fWritten << " track deposit(s) -> " << fPath << G4endl;
}

void SensorWriter::AddStep(const G4Step* step)
{
    const auto* pre = step->GetPreStepPoint();
    const auto* pv = pre->GetPhysicalVolume();
    if (!pv) return;
    const G4String& lv = pv->GetLogicalVolume()->GetName();
    int sensor = -1;
    for (std::size_t i = 0; i < fVolumes.size(); ++i)
        if (lv == fVolumes[i]) { sensor = static_cast<int>(i); break; }
    if (sensor < 0) return;

    const auto* track = step->GetTrack();
    auto& passes = fDeposits[{sensor, track->GetTrackID()}];
    const bool entering = pre->GetStepStatus() == fGeomBoundary;
    const bool first = passes.empty() || entering;
    if (first) passes.emplace_back();
    Deposit& d = passes.back();
    if (first) {
        d.pdg = track->GetDefinition()->GetPDGEncoding();
        d.parent = track->GetParentID();
        d.entered = entering;
        const auto* cp = track->GetCreatorProcess();
        d.creator = cp ? std::string(cp->GetProcessName()) : std::string("primary");
        d.in = pre->GetPosition();
        d.time = pre->GetGlobalTime();
        d.ke = pre->GetKineticEnergy();
    }
    d.out = step->GetPostStepPoint()->GetPosition();
    d.edep += step->GetTotalEnergyDeposit();
}

void SensorWriter::EndEvent(int eventID)
{
    if (!Enabled()) return;
    for (const auto& [key, passes] : fDeposits) for (const auto& d : passes) {
        if (d.edep <= 0) continue;
        ++fWritten;
        fOut << eventID << ',' << fVolumes[key.first] << ',' << key.second << ',' << d.parent << ','
             << d.pdg << ',' << d.creator << ',' << d.entered << ','
             << d.in.x() / mm << ',' << d.in.y() / mm << ',' << d.in.z() / mm << ','
             << d.out.x() / mm << ',' << d.out.y() / mm << ',' << d.out.z() / mm << ','
             << d.time / ns << ',' << d.ke / keV << ',' << d.edep / keV << '\n';
    }
}
