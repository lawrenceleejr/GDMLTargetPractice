#ifndef SENSORWRITER_H
#define SENSORWRITER_H

#include "globals.hh"
#include "G4ThreeVector.hh"
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

class G4Step;

/// Energy each track leaves in thin sensor volumes (/analysis/sensorVolumes),
/// one CSV line per crossing (a track curling in a field crosses a sensor many
/// times, centimetres apart: each pass is its own line): every particle that ionises counts,
/// whether it crossed the sensor or was set free inside it by a photon or a
/// neutron. Enough to digitise into pixels offline.
class SensorWriter {
public:
    void SetFile(const G4String& path) { fPath = path; }
    void SetVolumes(const G4String& list);
    bool Enabled() const { return !fVolumes.empty(); }

    void BeginRun();
    void EndRun();
    void BeginEvent() { fDeposits.clear(); }
    void AddStep(const G4Step* step);
    void EndEvent(int eventID);

private:
    struct Deposit {
        int pdg = 0, parent = 0;
        bool entered = false;        ///< crossed into the sensor (else born in it)
        std::string creator;
        G4ThreeVector in, out;       ///< first and last point [mm]
        double time = 0, ke = 0, edep = 0;
    };
    G4String fPath = "sensors.csv";
    std::vector<G4String> fVolumes;
    std::map<std::pair<int, int>, std::vector<Deposit>> fDeposits;   // (sensor, track): passes
    std::ofstream fOut;
    long fWritten = 0;
};

#endif
