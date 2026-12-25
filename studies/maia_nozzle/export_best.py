"""The chosen nozzle as files other people can load.

    python3 export_best.py n10py35i        # -> best/, the chosen one
    python3 export_best.py 22tp            # -> best/
    python3 export_best.py 22t alloy       # -> best/alloy/, the same bore in tungsten alloy

best/Nozzle_10deg_opt.xml      replaces Nozzle_10deg_v0.xml in k4geo's MAIA_v0
best/Beampipe_opt.xml          replaces Beampipe_o1_v01_02.xml: the pipe has to run on to
                               the shorter tip (names with an i: straight into its flat
                               face; others: closed by a beryllium cone), and the beam
                               volume has to follow the new bore
best/nozzle_opt.gdml           both nozzles, pipe and cone, as simulated here
best/best.json                 the bore, the material, and the volumes

A shape in pure tungsten has it in the core up to 2 m only (k4geo's material "Tungsten");
the core then becomes two volumes, NozzleW and NozzleWBack.

Outer surface, borated liner, cladding and everything beyond 2 m are k4geo's.
The XML is read back with the reader used for k4geo's own file and has to give
the simulated shape to a micron, clear of the beam everywhere.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import narrow
import nozzle as nzm
import poly
import pool
import round2 as r2
import search
import shape

BEST = Path(__file__).resolve().parent / "best"
K4_DIR = nzm.K4GEO_XML.parent
T_BE = 0.1                                  # wall of the closing cone [cm]
OUT_K = "Nozzle_rmax_zmin + Nozzle_outer_slope*({z}*cm - Nozzle_zmin)"
CORE = "13.47473619*cm"
LINE = "Nozzle_rmin_kink + Nozzle_bore_slope*({z}*cm - Nozzle_kink_z)"


def planes(points, sign=1):
    """zplane lines of the tungsten core: tip to 2 m, and 2 m to 595 cm."""
    s = "-" if sign < 0 else ""
    row = lambda z, a, b: f'            <zplane z="{s}{z}" rmin="{a}" rmax="{b}" />'
    out = []
    for z, r in points:
        zz, rr = f"{z:g}", f"{r:.5f}*cm"
        if z <= 100:
            out.append(row(f"{zz}*cm" if z != 100 else "Nozzle_kink_z", rr, OUT_K.format(z=zz)))
        if z >= 100:
            out.append(row(f"{zz}*cm" if z != 100 else "Nozzle_kink_z", rr, CORE))
    back = [row("200*cm", LINE.format(z=200), CORE),                 # k4geo's bore from here on
            row("204.48824*cm", LINE.format(z=204.48824), CORE), row("Nozzle_end_z", "Nozzle_rmin_end", "43*cm")]
    return "\n".join(out), "\n".join(back)


def nozzle_xml(name, points, pure=False):
    t = nzm.K4GEO_XML.read_text()
    for side, sign in (("right", 1), ("left", -1)):
        pat = rf'(<detector name="NozzleW_{side}".*?<material name="Tungsten_Alloy"/>\n).*?(\n        </detector>)'
        front, back = planes(points, sign)
        def body(m):
            if not pure:
                return m[1] + front + "\n" + back + m[2]
            return (m[1].replace("Tungsten_Alloy", "Tungsten") + front + m[2] + "\n\n"
                    + m[1].replace(f"NozzleW_{side}", f"NozzleWBack_{side}") + back + m[2])
        t, n = re.subn(pat, body, t, flags=re.S)
        assert n == 1
    head = (f"<!-- MAIA nozzle with an optimised bore, shape {name} of GDMLTargetPractice/studies/maia_nozzle.\n"
            "     Only the two NozzleW polycones differ from Nozzle_10deg_v0.xml, and only inside |z| = 2 m.\n"
            + ("     The core is pure tungsten up to 2 m and k4geo's alloy beyond.\n" if pure else "") +
            "     Nozzle_tip_zmax and Nozzle_rmin_tip no longer describe the tip: use it with Beampipe_opt.xml. -->\n")
    return head + t


def pipe_xml(name, points):
    """k4geo's wall as it is; a Be cone from its end to the lip; the beam volume along the new bore."""
    t = (K4_DIR / "Beampipe_o1_v01_02.xml").read_text()
    a = t.index("        <!-- Everything inside the beam pipe")
    zt = points[0][0]
    zp = lambda z, a, b, s="": f'            <zplane z="{s}{z}" rmin="{a}" rmax="{b}" />'
    zj, on = "Beampipe_wall_zjoint", "Nozzle_rmax_zmin + Nozzle_outer_slope*({z} - Nozzle_zmin)"
    lip = f"{zt:g}*cm"
    cone = lambda s: "\n".join(zp(z, f"{on.format(z=z)} - {T_BE}*cm - env_safety", f"{on.format(z=z)} - env_safety", s)
                               for z in (zj, f"({lip} - env_safety)"))
    inner = lambda z: f"{on.format(z=z)} - {T_BE}*cm - 2*env_safety"
    core = [zp(f"({lip})", "0", inner(lip), "-"), zp(zj, "0", inner(zj), "-"), zp(zj, "0", "Beampipe_inner_radius", "-"),
            zp(zj, "0", "Beampipe_inner_radius"), zp(zj, "0", inner(zj)), zp(f"({lip})", "0", inner(lip))]
    bore = lambda s: "\n".join([zp(f"{z:g}*cm", "0", f"{r:.5f}*cm - env_safety", s) for z, r in points]
                               + [zp("200*cm", "0", LINE.format(z=200) + " - env_safety", s),
                                  zp("Nozzle_end_z", "0", "Nozzle_rmin_end - env_safety", s)])
    det = lambda n, m, body, vis="BeamPipeVis": (f'        <detector name="{n}" type="DD4hep_PolyconeSupport" vis="{vis}">\n'
                                                 f'            <material name="{m}"/>\n{body}\n        </detector>\n')
    parts = ["        <!-- The nozzle now starts behind the end of the wall: a beryllium cone just inside\n"
             "             the 10 degree line closes the gap. -->\n",
             det("BeampipeCone_right", "Beryllium", cone("")), det("BeampipeCone_left", "Beryllium", cone("-")),
             "\n        <!-- Inside the pipe and the cone, one volume across the IP; then the bore. -->\n",
             det("BeampipeCore", "beam", "\n".join(core)),
             det("BeampipeBore_right", "beam", bore("")), det("BeampipeBore_left", "beam", bore("-"))]
    return (f"<!-- Beam pipe for Nozzle_10deg_opt.xml (shape {name}), from Beampipe_o1_v01_02.xml. -->\n"
            + t[:a] + "".join(parts) + "\n    </detectors>\n</lccdd>\n")


def straight_pipe_xml(name, points):
    """k4geo's cylinder runs on to the tip's face, which it meets squarely: no cone; one beam volume inside."""
    t = (K4_DIR / "Beampipe_o1_v01_02.xml").read_text()
    face = f"{points[0][0]:g}*cm"                         # the digits of the nozzle file
    for c in ("zjoint", "zend"):
        t, n = re.subn(rf'(<constant name="Beampipe_wall_{c}"\s+value=")[^"]*', rf"\g<1>{face} - env_safety", t)
        assert n == 1
    t, n = re.subn(r"        <!-- z at which the outer surface.*?-->\n", "        <!-- The wall runs as a cylinder up to the flat face of the nozzle's tip. -->\n", t, flags=re.S)
    t, m = re.subn(r"            <!-- Conical closing section.*?/>\n\n", "", t, flags=re.S)
    t, k = re.subn(r"<!-- Cylindrical part of the wall.*?-->", "<!-- The wall: a cylinder from the IP to the tip's face. -->", t, flags=re.S)
    assert (n, m, k) == (1, 1, 1)
    a = t.index("        <!-- Everything inside the beam pipe")
    zp = lambda z, b, s="": f'            <zplane z="{s}{z}" rmin="0" rmax="{b}" />'
    det = lambda n, body: (f'        <detector name="{n}" type="DD4hep_PolyconeSupport" vis="BeamPipeVis">\n'
                           f'            <material name="beam"/>\n{body}\n        </detector>\n')
    bore = lambda s: "\n".join([zp(f"{z:g}*cm" if i else face, f"{r:.5f}*cm - env_safety", s) for i, (z, r) in enumerate(points) if z < 200]
                               + [zp("200*cm - env_safety" if not s else "(200*cm - env_safety)", f"{points[-1][1]:.5f}*cm - env_safety", s),
                                  zp("200*cm - env_safety" if not s else "(200*cm - env_safety)", LINE.format(z=200) + " - env_safety", s), zp("Nozzle_end_z", "Nozzle_rmin_end - env_safety", s)])
    parts = ["        <!-- Inside the pipe, one volume across the IP; then the bore. -->\n",
             det("BeampipeCore", "\n".join([zp(face, "Beampipe_inner_radius - env_safety", "-"), zp(face, "Beampipe_inner_radius - env_safety")])),
             det("BeampipeBore_right", bore("")), det("BeampipeBore_left", bore("-"))]
    return (f"<!-- Beam pipe for Nozzle_10deg_opt.xml (shape {name}), from Beampipe_o1_v01_02.xml. -->\n"
            + t[:a] + "".join(parts) + "\n    </detectors>\n</lccdd>\n")


def constants():
    _, ns = nzm._k4geo_constants(BEST / "Nozzle_10deg_opt.xml")
    ns.update(env_safety=0.01)
    for c in ET.parse(BEST / "Beampipe_opt.xml").getroot().iter("constant"):
        ns[c.get("name")] = eval(c.get("value"), {"__builtins__": {}}, ns)
    return ns


def at(planes, z, k):
    """Radius k (1 inner, 2 outer) at z of a polycone given for z > 0."""
    return np.interp(z, [p[0] for p in planes], [p[k] for p in planes])


def check(t):
    got = nzm.k4geo_polycones(BEST / "Nozzle_10deg_opt.xml")
    ref = nzm.k4geo_polycones()
    assert all(got[k] == ref[k] for k in ref if "NozzleW_" not in k), "liner or cladding changed"
    pure = getattr(t, "material", "Tungsten_Alloy") == "Tungsten_Pure"
    assert got["NozzleW_right"][0] == got["NozzleW_left"][0] == ("Tungsten" if pure else "Tungsten_Alloy")
    for s in ("right", "left") if pure else ():
        mat, q = got.pop(f"NozzleWBack_{s}")
        assert mat == "Tungsten_Alloy"
        got[f"NozzleW_{s}"] = (None, got[f"NozzleW_{s}"][1] + q)
    p, m = got["NozzleW_right"][1], got["NozzleW_left"][1]
    assert np.allclose([(-a, b, c) for a, b, c in m], p, atol=1e-9), "left is not the mirror of right"
    z = np.concatenate([np.arange(t.points[0][0] + 1e-3, 199.99, 0.0137), np.arange(200.01, 595, 0.37)])
    bore = np.where(z < 200, np.interp(z, *zip(*t.points)), [r2.K4.r_bore(x) for x in z])
    out = np.array([r2.K4.r_out(x) if x < 100 else r2.K4.core_out(x) for x in z])
    d = max(abs(at(p, z, 1) - bore).max(), abs(at(p, z, 2) - out).max())
    assert d < 1e-4, f"XML and simulated shape differ by {d} cm"
    clear = (at(p, z, 1) - [nzm.stay_clear(x) if x > 15 else 0.3 for x in z]).min()
    assert clear > -1e-5, clear
    ns = constants()
    P = {x.get("name"): [tuple(eval(q.get(k), {"__builtins__": {}}, ns) for k in ("z", "rmin", "rmax")) for q in x.findall("zplane")]
         for x in ET.parse(BEST / "Beampipe_opt.xml").getroot().iter("detector") if x.findall("zplane")}
    b, core = P["BeampipeBore_right"], P["BeampipeCore"]
    assert (at(p, z, 1) - at(b, z, 2) > 0).all(), "beam volume touches the tungsten"
    if getattr(t, "straight", False):
        zw = ns["Beampipe_wall_zend"]
        assert "BeampipeCone_right" not in P and 0 < p[0][0] - zw < 0.02 and abs(core[-1][0] - p[0][0]) < 1e-5 and core[0][0] == -core[-1][0], (p[0], zw, core)
        zz = z[(z > p[0][0]) & (abs(z - 200) > 0.02)]
        assert (at(p, zz, 1) - at(b, zz, 2) < 0.02).all(), "air between the beam volume and the tungsten"
        assert p[0][1] < ns["Beampipe_inner_radius"] and p[0][2] > ns["Beampipe_outer_radius"], "the pipe misses the face"
    else:
        c = P["BeampipeCone_right"]
        zc = np.linspace(c[0][0] + 1e-4, c[1][0] - 1e-4, 200)
        assert (np.array([shape.r_out(x) for x in zc]) > at(c, zc, 2)).all() and (at(core, zc, 2) < at(c, zc, 1)).all()
        assert c[1][0] < p[0][0] and [q[0] for q in core] == sorted(q[0] for q in core)
    vol = lambda q: sum(np.pi * (z1 - z0) * ((o0 * o0 + o0 * o1 + o1 * o1) - (i0 * i0 + i0 * i1 + i1 * i1)) / 3
                        for (z0, i0, o0), (z1, i1, o1) in zip(q, q[1:]))
    w = {n: vol(q["NozzleW_right"][1]) + vol(q["NozzleWCludding_right"][1]) for n, q in (("k4geo", ref), ("best", got))}
    zone = {n: vol([(x, at(q["NozzleW_right"][1], x, 1), at(q["NozzleW_right"][1], x, 2)) for x in np.arange(q["NozzleW_right"][1][0][0], 100, 0.01)])
            for n, q in (("k4geo", ref), ("best", got))}
    print(f"XML = simulated shape within {1e4 * d:.2f} um; tungsten per nozzle [cm3]: {w}; first metre {zone}")
    return {"tungsten_cm3": w, "tungsten_first_metre_cm3": zone, "pipe": P}


def main(name, sub=""):
    global BEST
    BEST = BEST / sub
    BEST.mkdir(exist_ok=True)
    new = name[0] == "n"                        # narrow.py's shapes; the GDML gets real polyethylene
    t = narrow.tip(name) if new else pool.stored(name + "_pipe")
    t.check()
    assert not getattr(t, "lining", None), "linings are not exported"
    f = pool.OUT / "std" / name / "vector.json"
    par = {"parameters": dict(zip(search.NAMES, json.loads(f.read_text())))} if f.exists() else {}
    mat = getattr(t, "material", "Tungsten_Alloy")
    (BEST / "Nozzle_10deg_opt.xml").write_text(nozzle_xml(name, t.points, mat == "Tungsten_Pure"))
    (BEST / "Beampipe_opt.xml").write_text((straight_pipe_xml if getattr(t, "straight", False) else pipe_xml)(name, t.points))
    (BEST / "nozzle_opt.gdml").write_text(poly.tip(name + "_r").gdml() if new else r2.gdml(t))
    c = check(t)
    c.pop("pipe")
    (BEST / "best.json").write_text(json.dumps({"shape": name, **par, "core_to_2m": mat, "bore_cm": t.points, **c}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
