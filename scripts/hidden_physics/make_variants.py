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

Usage:
  python scripts/hidden_physics/make_variants.py --problems <input/one_keyhole> --out <dir> [--variant com40 ...]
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
}
BLOCK = re.compile(r'(?P<geom><geom name="(?P<name>obstacle_\d+_movable)" [^>]*/>)')
MASS = 0.1


def attr(tag, key):
    return re.search(rf'\b{key}="([^"]+)"', tag).group(1)


def direction(problem_id, block):
    digest = hashlib.sha256(f"{problem_id}:{block}".encode()).digest()
    return 2 * math.pi * int.from_bytes(digest[:8], "big") / 2**64


def inertial(tag, fraction, theta):
    """The <inertial> for one box geom, its centre of mass moved `fraction` of the way to the edge."""
    x, y, z = (float(v) for v in attr(tag, "pos").split())
    roll, pitch, yaw = (float(v) for v in attr(tag, "euler").split())
    assert roll == 0 and pitch == 0, tag
    hx, hy, hz = (float(v) for v in attr(tag, "size").split())
    ox, oy = fraction * hx * math.cos(theta), fraction * hy * math.sin(theta)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    pos = (x + c * ox - s * oy, y + s * ox + c * oy, z)
    inertia = (MASS / 3 * (hy * hy + hz * hz), MASS / 3 * (hx * hx + hz * hz), MASS / 3 * (hx * hx + hy * hy))
    element = (f'<inertial pos="{pos[0]!r} {pos[1]!r} {pos[2]!r}" euler="0 0 {yaw!r}" mass="{MASS!r}" '
               f'diaginertia="{inertia[0]!r} {inertia[1]!r} {inertia[2]!r}" />')
    return element, [ox, oy]


def make(xml, problem_id, spec):
    blocks = {}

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
        pairs = "".join(f'\n    <pair geom1="{name}" geom2="floor" condim="4" friction="{mu!r} {mu!r} 0.005 0.001 0.001" />'
                        for name in names)
        xml = xml.replace("</worldbody>", "</worldbody>\n  <contact>" + pairs + "\n  </contact>", 1)
        for name in names:
            blocks.setdefault(name, {})["floor_friction"] = mu
    assert blocks, "no movable blocks found"
    return xml, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path, help="a folder with manifest.jsonl (frozen 600 layout)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", action="append", choices=sorted(VARIANTS), help="default: all")
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    out_rows = []
    for name in args.variant or VARIANTS:
        spec = VARIANTS[name]
        for row in rows:
            source = args.problems / row["xml_relative_path"]
            text = source.read_text()
            assert hashlib.sha256(text.encode()).hexdigest() == row["xml_sha256"], source
            xml, blocks = make(text, row["problem_id"], spec)
            relative = Path(name) / row["xml_relative_path"]
            destination = args.out / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(xml)
            out_rows.append(dict(index=row["index"], problem_id=row["problem_id"], variant=name, spec=spec,
                                 source_xml_sha256=row["xml_sha256"], xml_relative_path=str(relative),
                                 xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), blocks=blocks))
    manifest = args.out / "manifest.jsonl"
    existing = [json.loads(line) for line in manifest.read_text().splitlines() if line] if manifest.exists() else []
    written = {(r["variant"], r["index"]) for r in out_rows}
    merged = [r for r in existing if (r["variant"], r["index"]) not in written] + out_rows
    merged.sort(key=lambda r: (r["variant"], r["index"]))
    manifest.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in merged))
    print(f"wrote {len(out_rows)} scenes to {args.out}")


if __name__ == "__main__":
    main()
