#include <sstream>
#include "ExitWriter.hh"

#include "G4SystemOfUnits.hh"
#include "G4Exception.hh"
#include "CLHEP/Units/PhysicalConstants.h"

#include "HepMC3/WriterAscii.h"
#include "HepMC3/GenEvent.h"
#include "HepMC3/GenParticle.h"
#include "HepMC3/GenVertex.h"
#include "HepMC3/Attribute.h"
#include "HepMC3/Units.h"

ExitWriter::ExitWriter() = default;

void ExitWriter::SetVolume(const G4String& name)
{
    fVolume = name;
    fVolumes.clear();
    std::string item;
    for (char ch : std::string(name) + ",") {
        if (ch == ',') {
            const auto a = item.find_first_not_of(" \t");
            const auto b = item.find_last_not_of(" \t");
            if (a != std::string::npos) fVolumes.emplace_back(item.substr(a, b - a + 1));
            item.clear();
        } else {
            item += ch;
        }
    }
    if (fVolumes.empty()) fVolumes.emplace_back("World");
}

ExitWriter::~ExitWriter() { EndRun(); }

void ExitWriter::BeginRun()
{
    if (!fEnabled) return;
    fWriter = std::make_unique<HepMC3::WriterAscii>(fPath);
    if (fWriter->failed()) {
        G4Exception("ExitWriter::BeginRun", "NoOutputFile", FatalException,
                    ("Could not open HepMC3 output file: " + fPath).c_str());
        return;
    }
    fWritten = 0;
    fEvents = 0;
    if (!fInfoPath.empty()) {
        fInfo = std::make_unique<std::ofstream>(fInfoPath);
        *fInfo << "event,status,pdg,ke_MeV,x_mm,y_mm,z_mm,t_ns,vx_mm,vy_mm,vz_mm,vertex_ke_MeV,"
                  "creator,vertex_volume,from_volume\n";
    }
    G4cout << "Exit HepMC3: recording particles "
           << (fEnter ? "entering " : "leaving ")
           << (fVolume.empty() ? G4String("the world") : fVolume)
           << " to " << fPath
           << " (min KE " << fMinKE / MeV << " MeV"
           << (fKill ? ", killing them at the boundary" : "")
           << ")." << G4endl;
}

void ExitWriter::EndRun()
{
    if (fInfo) { fInfo->close(); fInfo.reset(); }
    if (!fWriter) return;
    fWriter->close();
    fWriter.reset();
    G4cout << "Exit HepMC3: wrote " << fWritten << " particle(s) over "
           << fEvents << " event(s) to " << fPath << G4endl;
}

void ExitWriter::EndEvent(int eventID, int primaryPDG, double primaryEnergy,
                          double primaryMass, const G4ThreeVector& primaryMomentum)
{
    if (!fWriter) return;

    HepMC3::GenEvent evt(HepMC3::Units::MEV, HepMC3::Units::MM);
    evt.set_event_number(eventID);

    if (fInfo) {
        for (const auto& c : fCrossings) {
            *fInfo << eventID << ',' << c.status << ',' << c.pdg << ','
                   << (c.energy - c.mass) / MeV << ','
                   << c.position.x() / mm << ',' << c.position.y() / mm << ','
                   << c.position.z() / mm << ',' << c.time / ns << ','
                   << c.vertex.x() / mm << ',' << c.vertex.y() / mm << ','
                   << c.vertex.z() / mm << ',' << c.vertexKE / MeV << ','
                   << c.creator << ',' << c.vertexVolume << ',' << c.fromVolume << '\n';
        }
    }
    for (const auto& c : fCrossings) {
        // HepMC3 stores the vertex time as a length (x0 = c*t); the reader
        // divides by c to recover ns (see PrimaryGenerator::LoadEventFile).
        auto vtx = std::make_shared<HepMC3::GenVertex>(
            HepMC3::FourVector(c.position.x() / mm, c.position.y() / mm,
                               c.position.z() / mm,
                               (c.time * CLHEP::c_light) / mm));

        // Every vertex needs an incoming particle: HepMC3's ASCII READER
        // rejects a vertex written with an empty incoming list ("too few
        // particles were parsed"), so a bare outgoing-only vertex would produce
        // a file nothing can read back -- including our own /gun/hepmcFile.
        // The incoming leg is the primary that started the event (status 4),
        // which is also the provenance and matches the hand-off writer's shape.
        auto beam = std::make_shared<HepMC3::GenParticle>(
            HepMC3::FourVector(primaryMomentum.x() / MeV, primaryMomentum.y() / MeV,
                               primaryMomentum.z() / MeV,
                               (primaryEnergy + primaryMass) / MeV),
            primaryPDG, 4);
        beam->set_generated_mass(primaryMass / MeV);
        vtx->add_particle_in(beam);

        auto p = std::make_shared<HepMC3::GenParticle>(
            HepMC3::FourVector(c.px / MeV, c.py / MeV, c.pz / MeV, c.energy / MeV),
            c.pdg, c.status);
        p->set_generated_mass(c.mass / MeV);
        vtx->add_particle_out(p);
        evt.add_vertex(vtx);
        ++fWritten;
    }

    // Provenance as attributes: the primary that produced these crossings and
    // the surface they crossed. Attributes, not invented particles/vertices --
    // the beam is not the mother of a crossing in any HepMC sense.
    evt.add_attribute("gdmltp_primary_pdg",
                      std::make_shared<HepMC3::IntAttribute>(primaryPDG));
    evt.add_attribute("gdmltp_primary_ke",
                      std::make_shared<HepMC3::DoubleAttribute>(primaryEnergy / MeV));
    evt.add_attribute("gdmltp_primary_px",
                      std::make_shared<HepMC3::DoubleAttribute>(primaryMomentum.x() / MeV));
    evt.add_attribute("gdmltp_primary_py",
                      std::make_shared<HepMC3::DoubleAttribute>(primaryMomentum.y() / MeV));
    evt.add_attribute("gdmltp_primary_pz",
                      std::make_shared<HepMC3::DoubleAttribute>(primaryMomentum.z() / MeV));
    evt.add_attribute("gdmltp_exit_mode",
                      std::make_shared<HepMC3::StringAttribute>(
                          fEnter ? std::string("enter") : std::string("leave")));
    evt.add_attribute("gdmltp_exit_volume",
                      std::make_shared<HepMC3::StringAttribute>(
                          fVolume.empty() ? std::string("World") : std::string(fVolume)));

    fWriter->write_event(evt);
    ++fEvents;
}


void ExitWriter::SetSecondaryPdgs(const G4String& list)
{
    fSecondaryPdgs.clear();
    std::string item;
    std::string text(list);
    for (char& ch : text) if (ch == ',') ch = ' ';
    std::istringstream in(text);
    while (in >> item) fSecondaryPdgs.push_back(std::stoi(item));
}
