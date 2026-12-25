"""Weight and estimated cost of any design, read from the geometry that is simulated.

    python3 mass_cost.py k4geo s017 22c 22cp c7 c5      # results/mass_cost.json

Mass: every polycone of the GDML, volume times density, both nozzles together.
Cost: net mass times a price per kilogram of finished tungsten, three cases [USD/kg]:

    low   180   what detector studies used: CLIC CDR 180 CHF/kg for precise plates (2010
                prices, arXiv:1202.5940), LUXE 180 $/kg machined (2020)
    mid   300   metal at about 145 $/kg (China, December 2026) plus about 150 $/kg of fabrication
    high  500   metal at about 350 $/kg (APT in Rotterdam at 2,765 $ per 7.93 kg of
                tungsten, December 2026) plus the same fabrication

The 150 $/kg of fabrication is an estimate: LUXE's machined price less a raw metal
price of about 30 $/kg at that time. Borated polyethylene is taken at 15 $/kg, a guess that hardly
matters. Not included: a premium for pure tungsten, metal machined away, supports, cooling.
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRICE = {"low": 180.0, "mid": 300.0, "high": 500.0}
POLY = 15.0


def gdml_of(name):
    import nozzle as nzm
    if name == "k4geo":
        return nzm.gdml(nzm.Nozzle())
    if re.fullmatch(r"(c[\d.]+|n[\d.]+|k[\d.]+)(?!pure)\w*", name):
        import narrow
        return narrow.tip(name).check().gdml()
    if re.match(r"p[\d.]+[a-z]*\d*_", name):
        import poly
        return poly.tip(name).check().gdml()
    import pool
    import round2
    import round4
    f = pool.OUT / "std" / name.removesuffix("_pipe") / "shape.json"
    return round2.gdml(pool.stored(name) if f.exists() else round4.combo(name))


def mass(text):
    """{material: kg}, both nozzles."""
    rho = {m[1]: float(m[2]) for m in re.finditer(r'<material name="(\w+)".*?<D unit="g/cm3" value="([\d.eE+-]+)"', text, re.S)}
    mat = {m[2]: m[1] for m in re.finditer(r'<volume name="\w+">\s*<materialref ref="(\w+)"/>\s*<solidref ref="(\w+)"/>', text)}
    out = {}
    for m in re.finditer(r'<polycone name="(\w+)".*?</polycone>', text, re.S):
        k = mat.get(m[1])
        if k in (None, "Vacuum"):
            continue
        p = [tuple(float(re.search(a + r'="([-\d.eE+]+)"', l)[1]) for a in ("z", "rmin", "rmax")) for l in re.findall(r"<zplane[^>]*>", m[0])]
        cone = lambda h, a, b: math.pi * h / 3 * (a * a + a * b + b * b)
        v = sum(cone(abs(z1 - z0), b0, b1) - cone(abs(z1 - z0), a0, a1) for (z0, a0, b0), (z1, a1, b1) in zip(p, p[1:]))
        out[k] = out.get(k, 0.0) + v * rho[k] / 1000
    return out


def cost(name):
    m = mass(gdml_of(name))
    w = sum(v for k, v in m.items() if k.startswith("Tungsten"))
    poly = m.get("BCH2", 0.0)
    return {"kg": m, "tungsten_t": w / 1000, "pure_t": m.get("Tungsten_Pure", 0) / 1000, "total_t": sum(m.values()) / 1000,
            "MUSD": {k: (w * p + poly * POLY) / 1e6 for k, p in PRICE.items()}}


def compare(names):
    ref, out = cost("k4geo"), {}
    for n in names:
        c = out[n] = cost(n)
        c["change"] = {"t": c["total_t"] - ref["total_t"], "percent": 100 * (c["total_t"] / ref["total_t"] - 1),
                       "MUSD": {k: c["MUSD"][k] - ref["MUSD"][k] for k in PRICE}}
        d = c["change"]
        print(f"{n:9s} {c['total_t']:6.2f} t ({d['t']:+7.2f} t, {d['percent']:+6.1f}%)  tungsten {c['tungsten_t']:6.2f} t, pure {c['pure_t']:5.2f}   cost "
              + "  ".join(f"{k} {c['MUSD'][k]:5.2f} ({d['MUSD'][k]:+6.2f})" for k in PRICE) + "  M$")
    return out


if __name__ == "__main__":
    names = list(dict.fromkeys(["k4geo", *sys.argv[1:]]))
    f = HERE / "results" / "mass_cost.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **compare(names)}, indent=1))
