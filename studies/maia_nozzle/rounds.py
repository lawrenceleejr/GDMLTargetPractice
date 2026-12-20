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
    "shadow_R12": shadowed(1.20),
}

STAGES = {"round2": ROUND2}
