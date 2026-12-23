#ifndef LINEAGEWRITER_H
#define LINEAGEWRITER_H

#include "globals.hh"
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

class G4Step;

/// Ancestry of what crosses the FIRST exit volume (/analysis/lineage FILE).
///
/// For every recorded crossing, the complete step polyline of the crossing track
/// and of each ancestor back to the primary: where a leak was made, scattered and
/// streamed, which a creation vertex alone does not say. Nothing else is kept:
/// Geant4 tracks a shower depth first, so a track whose descendants have all ended
/// without a crossing is dropped at once and memory stays small even for a TeV
/// shower in tungsten.
///
/// FILE.csv        event,track,parent,pdg,creator,process,x_mm,y_mm,z_mm,ke_MeV
///                 one row per point, a track's first row (process "birth") being
///                 its creation point; an ancestor shared by several leaks is
///                 written once
/// FILE_leaks.csv  event,track,pdg,ke_MeV,x_mm,y_mm,z_mm,px,py,pz,t_ns,weight
class LineageWriter {
public:
    void SetFile(const G4String& f) { fPath = f; }
    void SetPdgs(const G4String& list);          ///< crossings that count (empty: all)
    void SetMaxTime(double t) { fMaxTime = t; }  ///< ignore later crossings (0: no limit)
    bool Enabled() const { return !fPath.empty(); }

    void BeginRun();
    void EndRun();
    void BeginEvent() { fNodes.clear(); fLeaks.clear(); }
    void AddStep(const G4Step* step);            ///< every step, before Finish
    void Crossing(const G4Step* step);           ///< this step ends on the watched surface
    void Finish(const G4Step* step);             ///< after any kill at the surface
    /// A secondary of `parent` was discarded before its first step (roulette).
    void Dropped(int parent);
    void EndEvent(int eventID);

private:
    struct Point { float x, y, z, ke; const std::string* process; };
    struct Node {
        int parent = 0, pdg = 0, pending = 0;    ///< pending: children not finished yet
        bool ended = false, leaks = false;
        const std::string* creator = nullptr;
        std::vector<Point> points;
    };
    struct Leak { int track, pdg; double v[9]; };

    void Release(int id);

    std::string fPath;
    double fMaxTime = 0;
    std::vector<int> fPdgs;
    std::unordered_map<int, Node> fNodes;
    std::vector<Leak> fLeaks;
    std::FILE* fOut = nullptr;
    std::FILE* fOutLeaks = nullptr;
};

#endif
