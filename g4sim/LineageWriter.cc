#include "LineageWriter.hh"

#include "G4Exception.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4VProcess.hh"
#include <algorithm>
#include <sstream>

namespace {
const std::string kPrimary = "primary", kBirth = "birth", kNone = "none";

const std::string* Name(const G4VProcess* p, const std::string* other)
{
    return p ? static_cast<const std::string*>(&p->GetProcessName()) : other;
}
}  // namespace

void LineageWriter::SetPdgs(const G4String& list)
{
    fPdgs.clear();
    std::string text(list);
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream in(text);
    int p;
    while (in >> p) fPdgs.push_back(p);
}

void LineageWriter::BeginRun()
{
    if (!Enabled()) return;
    const auto dot = fPath.rfind(".csv");
    const std::string leaks = fPath.substr(0, dot) + "_leaks.csv";
    fOut = std::fopen(fPath.c_str(), "w");
    fOutLeaks = std::fopen(leaks.c_str(), "w");
    if (!fOut || !fOutLeaks) {
        G4Exception("LineageWriter::BeginRun", "NoOutputFile", FatalException,
                    ("Could not open " + fPath).c_str());
        return;
    }
    std::fputs("event,track,parent,pdg,creator,process,x_mm,y_mm,z_mm,ke_MeV\n", fOut);
    std::fputs("event,track,pdg,ke_MeV,x_mm,y_mm,z_mm,px,py,pz,t_ns,weight\n", fOutLeaks);
}

void LineageWriter::EndRun()
{
    if (fOut) std::fclose(fOut);
    if (fOutLeaks) std::fclose(fOutLeaks);
    fOut = fOutLeaks = nullptr;
}

void LineageWriter::AddStep(const G4Step* step)
{
    const auto* track = step->GetTrack();
    Node& n = fNodes[track->GetTrackID()];
    if (n.points.empty()) {
        n.parent = track->GetParentID();
        n.pdg = track->GetDefinition()->GetPDGEncoding();
        n.creator = Name(track->GetCreatorProcess(), &kPrimary);
        const auto* pre = step->GetPreStepPoint();
        const auto& x = pre->GetPosition();
        n.points.push_back({float(x.x()), float(x.y()), float(x.z()),
                            float(pre->GetKineticEnergy() / MeV), &kBirth});
    }
    const auto* post = step->GetPostStepPoint();
    const auto& x = post->GetPosition();
    n.points.push_back({float(x.x()), float(x.y()), float(x.z()),
                        float(post->GetKineticEnergy() / MeV),
                        Name(post->GetProcessDefinedStep(), &kNone)});
    n.pending += static_cast<int>(step->GetSecondaryInCurrentStep()->size());
}

void LineageWriter::Crossing(const G4Step* step)
{
    const auto* track = step->GetTrack();
    const int pdg = track->GetDefinition()->GetPDGEncoding();
    if (!fPdgs.empty() && std::find(fPdgs.begin(), fPdgs.end(), pdg) == fPdgs.end()) return;
    const auto* post = step->GetPostStepPoint();
    if (fMaxTime > 0 && post->GetGlobalTime() > fMaxTime) return;
    const auto& x = post->GetPosition();
    const auto p = post->GetMomentum();
    fLeaks.push_back({track->GetTrackID(), pdg,
                      {post->GetKineticEnergy() / MeV, x.x(), x.y(), x.z(),
                       p.x() / MeV, p.y() / MeV, p.z() / MeV, post->GetGlobalTime() / ns,
                       track->GetWeight()}});
    for (int id = track->GetTrackID(); id;) {
        auto it = fNodes.find(id);
        if (it == fNodes.end() || it->second.leaks) break;
        it->second.leaks = true;
        id = it->second.parent;
    }
}

void LineageWriter::Finish(const G4Step* step)
{
    const auto status = step->GetTrack()->GetTrackStatus();
    if (status != fStopAndKill && status != fKillTrackAndSecondaries) return;
    const int id = step->GetTrack()->GetTrackID();
    auto it = fNodes.find(id);
    if (it == fNodes.end()) return;
    it->second.ended = true;
    it->second.points.shrink_to_fit();
    Release(id);
}

void LineageWriter::Dropped(int parent)
{
    auto it = fNodes.find(parent);
    if (it == fNodes.end()) return;
    --it->second.pending;
    Release(parent);
}

/// Drop a finished track without open descendants, then its parents in turn.
void LineageWriter::Release(int id)
{
    while (id) {
        auto it = fNodes.find(id);
        if (it == fNodes.end() || !it->second.ended || it->second.pending > 0) return;
        const int parent = it->second.parent;
        if (!it->second.leaks) fNodes.erase(it);
        auto up = fNodes.find(parent);
        if (up == fNodes.end()) return;
        --up->second.pending;
        id = parent;
    }
}

void LineageWriter::EndEvent(int eventID)
{
    if (!fOut) return;
    for (const auto& l : fLeaks) {
        std::fprintf(fOutLeaks, "%d,%d,%d", eventID, l.track, l.pdg);
        for (int i = 0; i < 7; ++i) std::fprintf(fOutLeaks, ",%.6g", l.v[i]);
        std::fprintf(fOutLeaks, ",%.4f,%.6g\n", l.v[7], l.v[8]);
    }
    for (const auto& [id, n] : fNodes) {
        if (!n.leaks) continue;
        for (const auto& p : n.points)
            std::fprintf(fOut, "%d,%d,%d,%d,%s,%s,%.2f,%.2f,%.2f,%.4g\n", eventID, id, n.parent,
                         n.pdg, n.creator->c_str(), p.process->c_str(), p.x, p.y, p.z, p.ke);
    }
}
