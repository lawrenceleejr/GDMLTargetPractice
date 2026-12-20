"""Minimal, fast HepMC3 ASCII reader/writer for the scoring-plane files g4sim's
exit writer produces (one vertex per crossing, an incoming status-4 primary
leg on each). Energies MeV, lengths mm, time ns."""
from __future__ import annotations

C_MM_PER_NS = 299.792458


def read_events(path, statuses=(1,)):
    """Yield {'number', 'attrs', 'particles': [{pdg, px, py, pz, e, m, x, y, z, t, status}]}.

    Particles with a status in `statuses` (default: final state, 1) are
    returned, each with its production vertex; statuses=None returns all
    but the status-4 incoming legs."""
    ev = None
    verts = {}
    pending = []     # (particle dict, production vertex id)
    e_scale, l_scale = 1.0, 1.0

    def finish():
        if ev is None:
            return None
        for p, vid in pending:
            v = verts.get(vid)
            if v is not None:
                p["x"], p["y"], p["z"], ct = (c * l_scale for c in v)
                p["t"] = ct / C_MM_PER_NS
            else:
                p["x"] = p["y"] = p["z"] = p["t"] = 0.0
            ev["particles"].append(p)
        return ev

    with open(path) as f:
        for line in f:
            tag = line[:2]
            if tag == "E ":
                done = finish()
                if done is not None:
                    yield done
                ev = {"number": int(line.split()[1]), "attrs": {}, "particles": []}
                verts, pending = {}, []
            elif tag == "U ":
                u = line.split()
                e_scale = 1e3 if u[1] == "GEV" else 1.0
                l_scale = 10.0 if u[2] == "CM" else 1.0
            elif tag == "A ":
                a = line.split(maxsplit=3)
                if len(a) == 4:
                    ev["attrs"][a[2]] = a[3].strip()
            elif tag == "V ":
                head, _, pos = line.partition("@")
                vid = int(head.split()[1])
                verts[vid] = tuple(float(c) for c in pos.split()[:4])
            elif tag == "P ":
                t = line.split()
                st = int(t[9])
                if (statuses is None and st == 4) or (statuses is not None and st not in statuses):
                    continue
                pending.append(({"pdg": int(t[3]), "status": st,
                                 "px": float(t[4]) * e_scale, "py": float(t[5]) * e_scale,
                                 "pz": float(t[6]) * e_scale, "e": float(t[7]) * e_scale,
                                 "m": float(t[8]) * e_scale}, int(t[2])))
            elif line.startswith("HepMC::Asciiv3-END"):
                break
    done = finish()
    if done is not None:
        yield done


def write_events(path, events):
    """Write events of status-1 particles, each on its own vertex (with the
    incoming status-4 leg g4sim's reader needs)."""
    with open(path, "w") as f:
        f.write("HepMC::Version 3.02.06\nHepMC::Asciiv3-START_EVENT_LISTING\n")
        for n, ev in enumerate(events):
            parts = ev["particles"]
            f.write(f"E {n} {len(parts)} {2 * len(parts)}\nU MEV MM\n")
            if "origin" in ev:
                f.write(f"A 0 origin {ev['origin']}\n")
            pid = 0
            for k, p in enumerate(parts, start=1):
                pid += 1
                f.write(f"P {pid} 0 13 0 0 0 0 0 4\n")
                f.write(f"V -{k} 0 [{pid}] @ {p['x']:.9e} {p['y']:.9e} {p['z']:.9e} "
                        f"{p['t'] * C_MM_PER_NS:.9e}\n")
                pid += 1
                f.write(f"P {pid} -{k} {p['pdg']} {p['px']:.12e} {p['py']:.12e} "
                        f"{p['pz']:.12e} {p['e']:.12e} {p['m']:.9e} 1\n")
        f.write("HepMC::Asciiv3-END_EVENT_LISTING\n")
