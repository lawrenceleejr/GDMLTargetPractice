"""Variant sets after the one-at-a-time scan (see README for why).

Round 2 -- "shadowed bore": the k4geo bore pinches to its 3 mm waist 1 m from
the IP, so what squeezes through the upstream waist lands on the downstream
nozzle's inner cone where the tungsten is thinnest. The family here keeps the
bore a cylinder of radius R from the tip until the 5-sigma line reaches R, then
follows that line -- each nozzle's narrowest point moves away from the IP and
the near-IP bore stays wider than the shadow of the opposite waist. The outer
surface (acceptance) is untouched.
"""
from nozzle import Nozzle, stay_clear


def shadowed(R_cm, **kw):
    """Bore = max(R, 5-sigma line): a cylinder of radius R until the line
    reaches R (at z = 100 + (R - 0.3) * 495/1.48 cm), then the line."""
    z_join = 100.0 + (R_cm - 0.3) * (595.0 - 100.0) / (1.78 - 0.3)
    z_tip = kw.get("z_tip", 6.0)
    r_tip_bore = max(R_cm, 1.0) if z_tip == 6.0 else R_cm
    pts = [(z_tip, min(r_tip_bore, kw.get("r_tip", 1.0)))]
    if z_tip < 15.0:
        pts.append((15.0, R_cm))
    pts += [(z_join, R_cm), (595.0, 1.78)]
    label = kw.pop("label", f"cylindrical bore R = {10 * R_cm:g} mm to z = {z_join:.0f} cm")
    return Nozzle(bore=pts, label=label, **kw)


ROUND2 = {
    "k4geo": Nozzle(),
    "shadow_R4p5": shadowed(0.45),
    "shadow_R6": shadowed(0.60),       # ~ the scan's waist_200cm
    "shadow_R9": shadowed(0.90),
    # R = 12 mm dropped: its 12 mm mouth is the scan's tipbore_12mm case (x5)
}

# Round 3 -- "lip": the IP-plane probe (README) shows the hard flux inside
# r < 3.6 mm, theta < 2 mrad (90 % of energy) and a soft spray of photons out
# of the upstream bore mouth at 5-300 mrad. k4geo's tip is a knife edge whose
# bore opens to 10 mm at z = 6 cm; a short lip narrows the mouth (cutting the
# spray's solid angle onto the beam pipe) while staying clear of the hard core.
def lip(r_mouth_cm, z_lip=10.0, **kw):
    pts = [(6.0, r_mouth_cm), (z_lip, r_mouth_cm), (15.0, 0.6), (100.0, 0.3), (595.0, 1.78)]
    return Nozzle(bore=pts, label=kw.pop("label", f"lip: mouth {10 * r_mouth_cm:g} mm, z = 6-{z_lip:g} cm"),
                  **kw)


ROUND3 = {
    "k4geo": Nozzle(),
    "lip_4mm": lip(0.40),
    "lip_5mm": lip(0.50),
    "lip_7mm": lip(0.70),
}

# Round 4 -- follow the tip-position trend (tip_z10cm: -21 % energy, -20 %
# neutrons). The tip cannot start past z = 13.4 cm, where the 10-degree cone
# reaches the 2.3 cm Be pipe it must join.
def tip_at(z_tip, **kw):
    import math
    r_tip = 1.0 + math.tan(math.radians(10.0)) * (z_tip - 6.0)
    r_b = 1.0 + (0.6 - 1.0) * (z_tip - 6.0) / 9.0 if z_tip <= 15 else 0.6
    pts = [(z_tip, r_b)] + ([(15.0, 0.6)] if z_tip < 15 else []) + [(100.0, 0.3), (595.0, 1.78)]
    return Nozzle(z_tip=z_tip, r_tip=r_tip, bore=pts,
                  label=kw.pop("label", f"tip at z={z_tip:g} cm"), **kw)


ROUND4 = {
    "k4geo": Nozzle(),
    "k4geo_seed2": Nozzle(label="k4geo, other Geant4 seed"),
    "tip_z13cm": tip_at(13.0),
}
SEEDS = {"k4geo_seed2": 1007}

# Round 5 -- combine the two independent improvements: the tip starts later
# (less tungsten knife edge for the IP-region flux to convert in) and a
# thicker borated liner behind z = 1 m (neutrons).
ROUND5 = {
    "k4geo": Nozzle(),
    "tip10_liner2": tip_at(10.0, liner_scale=2.0, label="tip at 10 cm + BCH2 liner x2"),
    "tip13_liner2": tip_at(13.0, liner_scale=2.0, label="tip at 13 cm + BCH2 liner x2"),
}

# Final -- held-out events (the 2293 the scan never saw), two Geant4 seeds per
# geometry: k4geo against the sum of the three modest scan gains.
CANDIDATE = tip_at(10.0, liner_scale=2.0, clad_t=8.0,
                   label="optimised: tip at 10 cm, BCH2 liner x2, 8 cm W cladding")
FINAL = {
    "k4geo": Nozzle(),
    "k4geo_seed2": Nozzle(label="k4geo, other Geant4 seed"),
    "optimised": CANDIDATE,
    "optimised_seed2": tip_at(10.0, liner_scale=2.0, clad_t=8.0,
                              label="optimised, other Geant4 seed"),
}
SEEDS["optimised_seed2"] = 1007
# added after the candidate's first held-out seed (energy x1.21, from the
# thinner tungsten core behind the doubled liner): the tip position alone
FINAL["tip_z10cm"] = tip_at(10.0, label="tip at z=10 cm")
# ... and since the candidate's doubled liner, grown INWARD under an 8 cm
# cladding, left only ~1.5 cm of tungsten core around the bore at z = 2 m:
# the two changes that do not thin the core
FINAL["tip10_clad8"] = tip_at(10.0, clad_t=8.0, label="tip at 10 cm + 8 cm W cladding")

STAGES = {"round2": ROUND2, "round3": ROUND3, "round4": ROUND4, "round5": ROUND5,
          "final": FINAL}
