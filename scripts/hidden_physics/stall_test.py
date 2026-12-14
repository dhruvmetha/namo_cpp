#!/usr/bin/env python3
"""At what block mass does the car stop being able to slide a block? Isolated push test.

The car has no force command: the push follower (src/navigation/push_path_follower.cpp) sets wheel speeds by
pure pursuit along a path that runs 0.5 m past the block (kPushPathExtendDistanceM), and the push lasts a fixed
(depth + 1) x control_steps_per_push ticks (namo_push_controller.cpp). So a block the car cannot slide ends
short, not late; and a block that moves under 0.2 mm per 150 ticks for 5 checks in a row aborts the push, which
is thrown away if the block moved under 1 cm and turned under 5 degrees.

One block in an empty copy of a frozen room (outer walls only, same car, floor, solver options): block at
(-0.15, 0), yaw 0, pushed towards +x from its left side (edge 45, the centre point of the left face; 31 and 37
are off-centre points of the same face) at depth 0, 2 and 4. Mass and block-floor friction change per run;
friction goes through one explicit <pair>, as in make_variants.py, so mu 1.0 reproduces today's contact.

Usage:
  python scripts/hidden_physics/stall_test.py --template <frozen scene xml> --out <dir> [--workers 8]
  python scripts/hidden_physics/stall_test.py --summarize <dir>
Writes <out>/xml/*.xml and <out>/results.jsonl (one row per push).
"""

import argparse
import itertools
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "python", REPO / "build_python"):
    sys.path.insert(0, str(path))

CONFIG = REPO / "config/namo_config_complete_skill15_car_1x.yaml"
MASSES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0, 5.0, 10.0)
SIZES = ((0.035, 0.035), (0.05, 0.035), (0.035, 0.05), (0.075, 0.05))   # half-extents x (push axis), y
EDGES = (45, 37, 31)          # left face: centre, 3 of 15, corner sample
DEPTHS = (0, 2, 4)
# Equal friction x mass at different splits, for the mass-vs-floor-friction check.
FRICTION_RUNS = ((0.5, 0.2), (0.5, 0.4), (0.5, 0.6), (1.5, 0.1), (1.5, 0.2), (1.5, 0.3), (1.5, 0.4), (2.0, 0.1), (3.0, 0.1))
# Car-block friction through explicit pairs (chassis boxes and wheels against the block); 1.0 is today's value.
CAR_MUS = (0.2, 0.5, 1.0, 1.5)
CAR_GEOMS = ("front_chassis_collision", "rear_chassis_collision", "left_wheel_collision", "right_wheel_collision")
START = (-0.15, 0.0)


def scene(template, size, mass, mu, car_mu=None):
    """The template room with its inner walls and blocks removed and one block at START."""
    xml = re.sub(r'\s*<geom name="wall_(\d+)"[^>]*/>', lambda m: m.group(0) if int(m.group(1)) <= 4 else "", template)
    xml = re.sub(r'\s*<body name="obstacle_\d+_movable">.*?</body>', "", xml, flags=re.S)
    hx, hy = size
    block = (f'\n    <body name="obstacle_0_movable">\n      <geom name="obstacle_0_movable" condim="4" '
             f'pos="{START[0]!r} {START[1]!r} 0.05" euler="0 0 0" friction="1 0.005 0.0001" rgba="1 1 0 1" '
             f'size="{hx!r} {hy!r} 0.05" type="box" mass="{mass!r}" />\n      <joint type="free" />\n    </body>')
    xml = xml.replace('\n    <site name="goal"', block + '\n    <site name="goal"', 1)
    assert xml.count("_movable\"") == 2 and "wall_5" not in xml, "template did not reduce to one block"
    pairs = []
    if mu is not None:
        pairs.append(f'<pair geom1="obstacle_0_movable" geom2="floor" condim="4" friction="{mu!r} {mu!r} 0.005 0.001 0.001" />')
    if car_mu is not None:   # car geoms default to friction 1 0.005 0.0001 and condim 3; MuJoCo mixes by max
        pairs += [f'<pair geom1="{g}" geom2="obstacle_0_movable" condim="4" friction="{car_mu!r} {car_mu!r} 0.005 0.0001 0.0001" />'
                  for g in CAR_GEOMS]
    if pairs:
        xml = xml.replace("</worldbody>", "</worldbody>\n  <contact>" + "".join("\n    " + p for p in pairs) + "\n  </contact>", 1)
    return xml


def run(job):
    import namo_rl

    path, size, mass, mu, car_mu = job
    env = namo_rl.RLEnvironment(path, str(CONFIG), False)
    env.reset()
    env.set_robot_goal(0.8, 0.8, 0.0)   # outside the room: with the inner walls gone the scene's own goal is reachable, and step() then does nothing
    s0 = env.get_full_state()
    before = env.get_observation()
    b0, r0 = [float(v) for v in before["obstacle_0_movable_pose"][:3]], [float(v) for v in before["robot_pose"][:3]]
    rows = []
    for edge, depth in itertools.product(EDGES, DEPTHS):
        env.set_full_state(s0)
        action = namo_rl.Action()
        action.object_id, action.x, action.y, action.theta = "obstacle_0_movable", b0[0], b0[1], b0[2]
        action.edge_idx, action.depth = edge, depth
        step = env.step(action)
        after = env.get_observation()
        b1, r1 = [float(v) for v in after["obstacle_0_movable_pose"][:3]], [float(v) for v in after["robot_pose"][:3]]
        rows.append(dict(size=list(size), mass=mass, floor_mu=mu if mu is not None else 1.0, explicit_pair=mu is not None,
                         car_mu=car_mu if car_mu is not None else 1.0, car_pair=car_mu is not None,
                         edge=edge, depth=depth, block_dx=b1[0] - b0[0], block_dy=b1[1] - b0[1],
                         block_dyaw_deg=math.degrees(math.atan2(math.sin(b1[2] - b0[2]), math.cos(b1[2] - b0[2]))),
                         robot_end=r1[:2], failure=str((step.info or {}).get("failure_reason", ""))))
    return rows


def summarize(out):
    """Distance the block travels, by mass and depth, against today's 0.1 kg; then equal friction x mass."""
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    dist = lambda r: math.hypot(r["block_dx"], r["block_dy"]) * 100
    get = {(tuple(r["size"]), r["mass"], r["floor_mu"], r["explicit_pair"], r["edge"], r["depth"]): r
           for r in rows if not r["car_pair"]}
    for size in SIZES:
        print(f"\nblock half-extents {size}: centre push (edge 45), cm moved at depth 0 / 2 / 4, share of 0.1 kg at depth 4, "
              "pushes thrown away as stuck (of 9)")
        base = dist(get[(size, 0.1, 1.0, False, 45, 4)])
        for m in MASSES:
            d = [dist(get[(size, m, 1.0, False, 45, k)]) for k in DEPTHS]
            stuck = sum("stuck" in get[(size, m, 1.0, False, e, k)]["failure"] for e in EDGES for k in DEPTHS)
            print(f"  {m:5.2f} kg  {d[0]:5.1f} {d[1]:5.1f} {d[2]:5.1f}  {d[2] / base:5.0%}  {stuck}")
    size = SIZES[0]
    print(f"\nequal friction x mass, block {size}, centre push depth 4 (cm)")
    pairs = [(mu, m) for mu, m in FRICTION_RUNS] + [(1.0, m) for m in MASSES]
    for product in sorted({round(mu * m, 3) for mu, m in FRICTION_RUNS}):
        cells = [(mu, m) for mu, m in pairs if round(mu * m, 3) == product]
        text = ", ".join(f"mu {mu} x {m} kg: {dist(get[(size, m, mu, mu != 1.0, 45, 4)]):.1f}" for mu, m in sorted(cells))
        print(f"  {product:.2f}: {text}")
    car = {(r["mass"], r["car_mu"], r["edge"], r["depth"]): r for r in rows if r["car_pair"]}
    nominal = {(r["mass"], r["edge"], r["depth"]): r for r in rows
               if tuple(r["size"]) == size and not r["explicit_pair"] and not r["car_pair"] and r["mass"] in (0.1, 0.3)}
    print(f"\ncar-block friction, block {size}, depth 4: cm moved / yaw degrees for edges {EDGES}")
    for m in (0.1, 0.3):
        for c in CAR_MUS:
            cells = [car[(m, c, e, 4)] for e in EDGES]
            same = all(car[(m, c, e, k)][f] == nominal[(m, e, k)][f] for e in EDGES for k in DEPTHS
                       for f in ("block_dx", "block_dy", "block_dyaw_deg")) if c == 1.0 else None
            print(f"  {m} kg, car mu {c}: " + ", ".join(f"{dist(r):.1f} / {r['block_dyaw_deg']:.1f}" for r in cells)
                  + ("" if same is None else f"   (pair at 1.0 identical to no pair: {same})"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    template = args.template.read_text()
    (args.out / "xml").mkdir(parents=True, exist_ok=True)
    runs = [(size, m, None, None) for size in SIZES for m in MASSES]
    runs += [(size, m, 1.0, None) for size in SIZES[:1] for m in (0.1, 0.3)]          # the pair at mu 1.0 must match no pair
    runs += [(size, m, mu, None) for size in SIZES[:1] for mu, m in FRICTION_RUNS]
    runs += [(size, m, None, c) for size in SIZES[:1] for m in (0.1, 0.3) for c in CAR_MUS]   # car pair at 1.0 likewise
    jobs = []
    for size, mass, mu, car_mu in runs:
        name = (f"h{size[0]:.3f}x{size[1]:.3f}_m{mass:.2f}" + (f"_mu{mu:.1f}" if mu is not None else "")
                + (f"_car{car_mu:.1f}" if car_mu is not None else ""))
        path = args.out / "xml" / f"{name}.xml"
        path.write_text(scene(template, size, mass, mu, car_mu))
        jobs.append((str(path), size, mass, mu, car_mu))
    with ProcessPoolExecutor(max_workers=args.workers) as pool, open(args.out / "results.jsonl", "w") as out:
        for rows in pool.map(run, jobs):
            out.writelines(json.dumps(r) + "\n" for r in rows)
            r = rows[0]
            print(f"size {r['size']} mass {r['mass']} mu {r['floor_mu']}: centre push depth 0/2/4 moves "
                  + " / ".join(f"{math.hypot(x['block_dx'], x['block_dy']) * 100:.1f}" for x in rows[:3]) + " cm", flush=True)


if __name__ == "__main__":
    main()
