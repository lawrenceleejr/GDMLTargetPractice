#ifndef SOLENOIDFIELD_H
#define SOLENOIDFIELD_H

#include "G4MagneticField.hh"
#include <cmath>

/// Field of a thin finite solenoid about the z axis, centred at the origin, no
/// iron: the exact on-axis Bz(z), scaled to B0 at the centre, with the radial
/// component that keeps div B = 0 to first order in r (good for r well inside
/// the coil radius).
class SolenoidField : public G4MagneticField {
public:
    SolenoidField(G4double b0, G4double radius, G4double halfLength)
        : fR2(radius * radius), fL(halfLength),
          fScale(b0 * std::sqrt(halfLength * halfLength + radius * radius) / (2 * halfLength)) {}

    void GetFieldValue(const G4double p[4], G4double* b) const override {
        const G4double a = p[2] + fL, c = p[2] - fL;
        const G4double sa = std::sqrt(a * a + fR2), sc = std::sqrt(c * c + fR2);
        const G4double slope = fScale * fR2 * (1 / (sa * sa * sa) - 1 / (sc * sc * sc));
        b[0] = -0.5 * p[0] * slope;
        b[1] = -0.5 * p[1] * slope;
        b[2] = fScale * (a / sa - c / sc);
    }

private:
    G4double fR2, fL, fScale;
};

#endif
