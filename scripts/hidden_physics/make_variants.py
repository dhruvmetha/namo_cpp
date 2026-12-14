#!/usr/bin/env python3
"""Write hidden-physics copies of a scene set: same geometry and start, different block physics.

Every movable block in a room gets the variant's physics. The copies change only dynamics:
- COM shift: an explicit <inertial> inside the block's body, offset from the box centre by
  (f*hx*cos(theta), f*hy*sin(theta)) in the box's own frame, where hx, hy are the half-extents.
  Mass stays 0.1 and the inertia stays the uniform box's. theta comes from sha256(problem_id, block),
  so every level of one block shifts along the same direction. The env reads block poses from the
  geom (namo_environment.cpp:422-428), so the ranker's inputs cannot see the shift.
- Block-floor friction: one explicit <pair> per block with the floor. MuJoCo otherwise takes the
  larger of the two geoms' frictions (block 1.0, floor 0.5), so the block's own value cannot go
  below 0.5. A pair replaces that contact; at mu 1.0 it reproduces today's mixed values exactly
  (friction 1 1 0.005 0.001 0.001, condim 4, default solref/solimp; checked with mujoco 3.2.7).

com0 and mu10 are controls: they use the same XML elements at today's values, so the runs on them
must match nominal runs up to simulator jitter.

mix00..mix09 are mixed worlds: every block draws its own centre-of-mass fraction uniform in [0, 0.6],
its own direction uniform on the circle, and its own floor friction uniform in [0.5, 1.5], from
sha256(problem_id, world, block). Ranges set with Dhruv on 2026-11-30.

comr00..comr09 are centre-of-mass-only worlds: comrNN draws from mixNN's key, so every block has exactly
mixNN's shift, and friction stays at today's value (no contact pairs). mixNN against comrNN therefore
differs only in friction, and comrNN against the frozen scene only in centre of mass.

mass00..mass09 change only each block's mass, uniform in [0.05, 0.3] kg (today 0.1), centre of mass at
the box centre and today's friction. masscom00..masscom09 add comrNN's centre-of-mass shifts to the same
masses, so masscomNN against comrNN differs only in mass. All draw from mixNN's key. The inertia is the
uniform box's at the new mass.

Sweeps on the blocking object only (the problem's door objects; every other block untouched): bm005, bm010,
bm020, bm030, bm050 set its mass to 0.05/0.1/0.2/0.3/0.5 kg; bc00, bc20, bc40, bc60 move its centre of mass
0/20/40/60% of the way to the edge along the fixed per-block direction of com20/40/60. bm010 and bc00 are
controls at today's values.

Set v2 (--set v2, written to keyhole600_variants_v2; levels from scripts/hidden_physics/stall_test.py, 2026-12-14). The
car has no force command and never stalls outright in this simulator: a depth-4 centre push moves a block 22.7 cm at
0.1 kg, 14.5 at 0.3, 8.5 at 0.5, 2.5 at 1.0 and 0 at 5 kg. Its push force tops out near 5-6 N, so by Coulomb it should
stop near 0.55-0.6 kg at floor friction 1.0; beyond that the block moves only through MuJoCo's soft-contact creep.
- Mass goes through the geom's own mass attribute (MuJoCo computes the uniform box inertia from it), not an
  <inertial>, so the 0.1 kg control is byte-identical to the frozen scene.
- dm010 (control), dm020, dm030, dm050, dm100, dm500: the door objects' mass. dm100 is CREEP-ONLY (past the Coulomb
  limit; draw no conclusion from it alone). dm500 is immovable: every depth 2-4 push aborts as stuck.
- df05, df10 (control), df15, df20: the door objects' floor friction, one <pair> each as in mu05/mu15. The car still
  moves a 0.1 kg block at 2.0 (14.3 cm at depth 4).
- dc02, dc05, dc10 (control), dc15: the door objects' friction against the car, one <pair> per car geom (both chassis
  boxes and both wheels). Car geoms default to friction 1 0.005 0.0001 and condim 3, blocks to the same friction and
  condim 4; MuJoCo mixes by max, so the 1.0 pair is friction "1 1 0.005 0.0001 0.0001" and condim 4.
- wm00..wm09: every block's mass drawn by sha256(problem, world, block) from 0.1 kg p=0.25, 0.2 p=0.25, 0.3 p=0.2,
  0.5 p=0.2, 5.0 (immovable) p=0.1. The creep-only 1.0 kg level is left out. Rows carry door_immovable.
- wc00..wc09: every block's car friction drawn the same way from 0.2, 0.5, 1.0, 1.5 at p=0.25 each.
- dw02, dw05, dw10 (control), dw15: the door objects' friction against every wall geom; db02, db05, db10 (control),
  db15: against every other movable block. Walls and blocks both default to friction 1 0.005 0.0001 and condim 4, so
  the 1.0 pair is friction "1 1 0.005 0.0001 0.0001". push_contacts.py found these contacts common: 69% of first-push
  openers touch a wall or another block (86% on hard).
- ww00..ww09: every block's wall friction drawn by hash from 0.2, 0.5, 1.0, 1.5 at p=0.25 each; wb00..wb09: every pair
  of blocks draws its friction the same way, keyed by the sorted pair.

Usage:
  python scripts/hidden_physics/make_variants.py --problems <input/one_keyhole> --out <dir> [--variant com40 ...]
  python scripts/hidden_physics/make_variants.py --set v2 --problems <input/one_keyhole> --out <v2 dir> [--variant dm050 ...]
Writes <out>/<variant>/<xml_relative_path> and <out>/manifest.jsonl (one row per problem and variant).
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

VARIANTS = {
    "com0": dict(com=0.0),
    "com20": dict(com=0.2),
    "com40": dict(com=0.4),
    "com60": dict(com=0.6),
    "mu10": dict(mu=1.0),
    "mu05": dict(mu=0.5),
    "mu15": dict(mu=1.5),
    **{f"mix{k:02d}": dict(mix=dict(com=[0.0, 0.6], mu=[0.5, 1.5])) for k in range(10)},
    **{f"comr{k:02d}": dict(mix=dict(com=[0.0, 0.6], mu=None, key=f"mix{k:02d}")) for k in range(10)},
    **{f"mass{k:02d}": dict(mix=dict(com=[0.0, 0.0], mu=None, mass=[0.05, 0.3], key=f"mix{k:02d}")) for k in range(10)},
    **{f"masscom{k:02d}": dict(mix=dict(com=[0.0, 0.6], mu=None, mass=[0.05, 0.3], key=f"mix{k:02d}")) for k in range(10)},
    **{f"bm{round(m * 100):03d}": dict(blockers=dict(mass=m, com=0.0)) for m in (0.05, 0.1, 0.2, 0.3, 0.5)},
    **{f"bc{round(f * 100):02d}": dict(blockers=dict(mass=0.1, com=f)) for f in (0.0, 0.2, 0.4, 0.6)},
}
CREEP_ONLY = "past the Coulomb limit (about 0.55-0.6 kg at floor friction 1.0): the block moves only by soft-contact creep"
WHOLE_MASS = ((0.1, 0.25), (0.2, 0.25), (0.3, 0.2), (0.5, 0.2), (5.0, 0.1))
WHOLE_CAR = ((0.2, 0.25), (0.5, 0.25), (1.0, 0.25), (1.5, 0.25))
VARIANTS_V2 = {
    **{f"dm{round(m * 100):03d}": dict(scope="door", mass=m, **({"note": CREEP_ONLY} if m == 1.0 else {}))
       for m in (0.1, 0.2, 0.3, 0.5, 1.0, 5.0)},
    **{f"df{round(mu * 10):02d}": dict(scope="door", floor_mu=mu) for mu in (0.5, 1.0, 1.5, 2.0)},
    **{f"dc{round(mu * 10):02d}": dict(scope="door", car_mu=mu) for mu in (0.2, 0.5, 1.0, 1.5)},
    **{f"wm{k:02d}": dict(scope="all", mass_levels=WHOLE_MASS) for k in range(10)},
    **{f"wc{k:02d}": dict(scope="all", car_levels=WHOLE_CAR) for k in range(10)},
    **{f"dw{round(mu * 10):02d}": dict(scope="door", wall_mu=mu) for mu in (0.2, 0.5, 1.0, 1.5)},
    **{f"db{round(mu * 10):02d}": dict(scope="door", block_mu=mu) for mu in (0.2, 0.5, 1.0, 1.5)},
    **{f"ww{k:02d}": dict(scope="all", wall_levels=WHOLE_CAR) for k in range(10)},
    **{f"wb{k:02d}": dict(scope="all", block_levels=WHOLE_CAR) for k in range(10)},
}
CAR_GEOMS = ("front_chassis_collision", "rear_chassis_collision", "left_wheel_collision", "right_wheel_collision")
BLOCK = re.compile(r'(?P<geom><geom name="(?P<name>obstacle_\d+_movable)" [^>]*/>)')
MASS = 0.1


def attr(tag, key):
    return re.search(rf'\b{key}="([^"]+)"', tag).group(1)


def direction(problem_id, block):
    digest = hashlib.sha256(f"{problem_id}:{block}".encode()).digest()
    return 2 * math.pi * int.from_bytes(digest[:8], "big") / 2**64


def uniforms(*key, n=3):
    digest = hashlib.sha256(":".join(key).encode()).digest()
    return [int.from_bytes(digest[i:i + 8], "big") / 2**64 for i in (0, 8, 16, 24)[:n]]


def pairs_element(frictions):
    pairs = "".join(f'\n    <pair geom1="{name}" geom2="floor" condim="4" friction="{mu!r} {mu!r} 0.005 0.001 0.001" />'
                    for name, mu in frictions.items())
    return "</worldbody>\n  <contact>" + pairs + "\n  </contact>"


def inertial(tag, fraction, theta, mass=MASS):
    """The <inertial> for one box geom, its centre of mass moved `fraction` of the way to the edge."""
    x, y, z = (float(v) for v in attr(tag, "pos").split())
    roll, pitch, yaw = (float(v) for v in attr(tag, "euler").split())
    assert roll == 0 and pitch == 0, tag
    hx, hy, hz = (float(v) for v in attr(tag, "size").split())
    ox, oy = fraction * hx * math.cos(theta), fraction * hy * math.sin(theta)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    pos = (x + c * ox - s * oy, y + s * ox + c * oy, z)
    inertia = (mass / 3 * (hy * hy + hz * hz), mass / 3 * (hx * hx + hz * hz), mass / 3 * (hx * hx + hy * hy))
    element = (f'<inertial pos="{pos[0]!r} {pos[1]!r} {pos[2]!r}" euler="0 0 {yaw!r}" mass="{mass!r}" '
               f'diaginertia="{inertia[0]!r} {inertia[1]!r} {inertia[2]!r}" />')
    return element, [ox, oy]


def pick(levels, u):
    """The level whose cumulative probability first exceeds u."""
    total = 0.0
    for value, probability in levels:
        total += probability
        if u < total:
            return value
    return levels[-1][0]


def make_v2(xml, problem_id, spec, variant, door_objects):
    """Set v2: change mass (the geom's attribute), floor friction or car friction of the door objects or every block."""
    assert abs(sum(p for _, p in spec.get("mass_levels", ((0, 1),))) - 1) < 1e-12
    assert "<contact>" not in xml and 'name="floor"' in xml and all(f'name="{g}"' in xml for g in CAR_GEOMS)
    blocks, pairs = {}, []

    def edit(match):
        tag, name = match.group("geom"), match.group("name")
        if spec["scope"] == "door" and name not in door_objects:
            return tag
        assert tag.count('mass="0.1"') == 1 and attr(tag, "type") == "box", tag
        entry = {}
        if "mass" in spec or "mass_levels" in spec:
            entry["mass"] = spec["mass"] if "mass" in spec else pick(spec["mass_levels"], uniforms(problem_id, variant, name, "mass", n=1)[0])
            tag = tag.replace('mass="0.1"', f'mass="{entry["mass"]!r}"')
        if "floor_mu" in spec:
            entry["floor_friction"] = mu = spec["floor_mu"]
            pairs.append(f'<pair geom1="{name}" geom2="floor" condim="4" friction="{mu!r} {mu!r} 0.005 0.001 0.001" />')
        if "car_mu" in spec or "car_levels" in spec:
            entry["car_friction"] = mu = spec["car_mu"] if "car_mu" in spec else pick(spec["car_levels"], uniforms(problem_id, variant, name, "car", n=1)[0])
            pairs.extend(f'<pair geom1="{g}" geom2="{name}" condim="4" friction="{mu!r} {mu!r} 0.005 0.0001 0.0001" />' for g in CAR_GEOMS)
        if "wall_mu" in spec or "wall_levels" in spec:
            entry["wall_friction"] = mu = spec["wall_mu"] if "wall_mu" in spec else pick(spec["wall_levels"], uniforms(problem_id, variant, name, "wall", n=1)[0])
            pairs.extend(f'<pair geom1="{name}" geom2="{w}" condim="4" friction="{mu!r} {mu!r} 0.005 0.0001 0.0001" />' for w in walls)
        blocks[name] = entry
        return tag

    walls = re.findall(r'<geom name="(wall_\d+)"', xml)
    movables = [m.group("name") for m in BLOCK.finditer(xml)]
    assert walls and all(f'<geom name="{w}" condim="4"' in xml and f'name="{w}" condim="4" friction' not in xml for w in walls)
    xml = BLOCK.sub(edit, xml)
    if "block_mu" in spec or "block_levels" in spec:   # one pair per pair of blocks, a changed block on at least one side
        changed = set(blocks)
        for i, a in enumerate(movables):
            for b in movables[i + 1:]:
                if a not in changed and b not in changed:
                    continue
                key = "|".join(sorted((a, b)))
                mu = spec["block_mu"] if "block_mu" in spec else pick(spec["block_levels"], uniforms(problem_id, variant, key, "block", n=1)[0])
                for x, y in ((a, b), (b, a)):
                    if x in changed:
                        blocks[x].setdefault("block_friction", {})[y] = mu
                pairs.append(f'<pair geom1="{a}" geom2="{b}" condim="4" friction="{mu!r} {mu!r} 0.005 0.0001 0.0001" />')
    if pairs:
        xml = xml.replace("</worldbody>", "</worldbody>\n  <contact>" + "".join("\n    " + p for p in pairs) + "\n  </contact>", 1)
    assert blocks and (spec["scope"] == "all" or set(blocks) == set(door_objects)), (problem_id, door_objects)
    return xml, blocks


def make(xml, problem_id, spec, variant="", door_objects=()):
    blocks = {}
    if "blockers" in spec:
        mass, fraction = spec["blockers"]["mass"], spec["blockers"]["com"]

        def add_blocker(match):
            tag, name = match.group("geom"), match.group("name")
            if name not in door_objects:
                return tag
            assert attr(tag, "mass") == "0.1" and attr(tag, "type") == "box", tag
            theta = direction(problem_id, name)
            element, offset = inertial(tag, fraction, theta, mass)
            blocks[name] = dict(com_fraction=fraction, theta=theta, com_offset_local=offset, mass=mass)
            return tag + "\n      " + element

        xml = BLOCK.sub(add_blocker, xml)
        assert blocks and set(blocks) == set(door_objects), (problem_id, door_objects)
        return xml, blocks
    if "mix" in spec:
        (c0, c1), mu_range = spec["mix"]["com"], spec["mix"]["mu"]

        def add_mixed(match):
            tag, name = match.group("geom"), match.group("name")
            assert attr(tag, "mass") == "0.1" and attr(tag, "type") == "box", tag
            u_com, u_theta, u_mu = uniforms(problem_id, spec["mix"].get("key", variant), name)
            fraction, theta = c0 + (c1 - c0) * u_com, 2 * math.pi * u_theta
            mass = MASS
            if spec["mix"].get("mass"):
                m0, m1 = spec["mix"]["mass"]
                mass = m0 + (m1 - m0) * uniforms(problem_id, spec["mix"]["key"], name, n=4)[3]
            element, offset = inertial(tag, fraction, theta, mass)
            blocks[name] = dict(com_fraction=fraction, theta=theta, com_offset_local=offset)
            if spec["mix"].get("mass"):
                blocks[name]["mass"] = mass
            if mu_range:
                blocks[name]["floor_friction"] = mu_range[0] + (mu_range[1] - mu_range[0]) * u_mu
            return tag + "\n      " + element

        assert "<contact>" not in xml and 'name="floor"' in xml
        xml = BLOCK.sub(add_mixed, xml)
        if mu_range:
            xml = xml.replace("</worldbody>", pairs_element({n: b["floor_friction"] for n, b in blocks.items()}), 1)
        assert blocks, "no movable blocks found"
        return xml, blocks

    def add_inertial(match):
        tag, name = match.group("geom"), match.group("name")
        assert attr(tag, "mass") == "0.1" and attr(tag, "type") == "box", tag
        theta = direction(problem_id, name)
        element, offset = inertial(tag, spec["com"], theta)
        blocks[name] = dict(com_fraction=spec["com"], theta=theta, com_offset_local=offset)
        return tag + "\n      " + element

    if "com" in spec:
        xml = BLOCK.sub(add_inertial, xml)
    if "mu" in spec:
        assert "<contact>" not in xml and 'name="floor"' in xml
        mu = spec["mu"]
        names = [match.group("name") for match in BLOCK.finditer(xml)]
        xml = xml.replace("</worldbody>", pairs_element({name: mu for name in names}), 1)
        for name in names:
            blocks.setdefault(name, {})["floor_friction"] = mu
    assert blocks, "no movable blocks found"
    return xml, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path, help="a folder with manifest.jsonl (frozen 600 layout)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--set", default="v1", choices=("v1", "v2"), help="v2: the stall-tied families, kept out of the v1 folder")
    parser.add_argument("--variant", action="append", choices=sorted(VARIANTS) + sorted(VARIANTS_V2), help="default: all of the set")
    args = parser.parse_args()
    table = VARIANTS_V2 if args.set == "v2" else VARIANTS
    assert all(name in table for name in args.variant or ()), f"--variant must belong to --set {args.set}"
    assert (args.set == "v2") == args.out.name.endswith("_v2"), "set v2 writes only to a folder ending in _v2, set v1 never"

    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    out_rows = []
    for name in args.variant or table:
        spec = table[name]
        for row in rows:
            source = args.problems / row["xml_relative_path"]
            text = source.read_text()
            assert hashlib.sha256(text.encode()).hexdigest() == row["xml_sha256"], source
            maker = make_v2 if args.set == "v2" else make
            xml, blocks = maker(text, row["problem_id"], spec, name, row["boundary_objects"])
            relative = Path(name) / row["xml_relative_path"]
            destination = args.out / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(xml)
            out_rows.append(dict(index=row["index"], problem_id=row["problem_id"], variant=name, spec=spec,
                                 source_xml_sha256=row["xml_sha256"], xml_relative_path=str(relative),
                                 xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), blocks=blocks,
                                 **({"door_immovable": any(blocks[d].get("mass", 0) >= 5.0 for d in row["boundary_objects"])}
                                    if args.set == "v2" else {})))
    manifest = args.out / "manifest.jsonl"
    existing = [json.loads(line) for line in manifest.read_text().splitlines() if line] if manifest.exists() else []
    written = {(r["variant"], r["index"]) for r in out_rows}
    merged = [r for r in existing if (r["variant"], r["index"]) not in written] + out_rows
    merged.sort(key=lambda r: (r["variant"], r["index"]))
    manifest.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in merged))
    print(f"wrote {len(out_rows)} scenes to {args.out}")


if __name__ == "__main__":
    main()
