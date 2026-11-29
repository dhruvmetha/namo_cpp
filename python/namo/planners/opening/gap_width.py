"""Gap width: a dense stand-in for MORE's grasp score (card EXP-2026-11-29-more-shaped-reward).

MORE's tree reward is 0.2 * clamp(q, 0, 1) + 1 when the target is graspable, with q the grasp
network's score of the target (arc-l/more mcts/push.py:60-69). That score rises as clutter around
the target clears, so a push that helps before the grasp is possible still earns up to 0.2. Our
MORE port (more_vendor.py NamoPushState.push_result) put the reachable goal-sample fraction in q's
place, which stays 0 or under 0.04 until the push opens. This module gives q a value that rises as
the blocker clears the doorway.

How it is measured. The wavefront grows every obstacle box by r = max(robot half-extents) + the
tier-1 margin in the box's own frame and marks a cell centre blocked when it falls inside a grown
box (goal_tolerance_utils.hpp:16-45, wavefront_grid.cpp:66-95), then joins free cells 8-connected.
So for a cell centre c,

    D(c) = min over obstacle boxes of max(|lx| - hx, |ly| - hy)

(lx, ly: c in the box frame; hx, hy: half-extents; negative inside the box) is the largest
inflation at which c is still free. The bottleneck b is the largest t at which one 8-connected
component of {D > t} holds both a robot-region cell and a goal-sample cell: the widest robot that
could pass between the two regions. q = clamp(b / r, 0, 1), which is 1 where the wavefront itself
joins the regions and grows as the gap widens below that.

The grid is the wavefront's own (origin, resolution, size from get_region_snapshot), so q = 1
agrees with the wavefront's reachability up to the wavefront's 3x3 clearance around the robot
cell. No simulator call: one snapshot and numpy.
"""
import math

import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), dtype=bool)


def scene_boxes(env):
    """Every obstacle box at the current state as (cx, cy, yaw, hx, hy): walls from object info,
    movables from the observation, the robot excluded."""
    info = env.get_object_info()
    obs = env.get_observation()
    boxes = []
    for name, v in info.items():
        if name == "robot":
            continue
        if "pos_x" in v:
            yaw = 2.0 * math.atan2(float(v.get("quat_z", 0.0)), float(v.get("quat_w", 1.0)))
            boxes.append((float(v["pos_x"]), float(v["pos_y"]), yaw, float(v["size_x"]), float(v["size_y"])))
        elif f"{name}_pose" in obs:
            p = obs[f"{name}_pose"]
            boxes.append((float(p[0]), float(p[1]), float(p[2]), float(v["size_x"]), float(v["size_y"])))
    return boxes


def clearance_field(boxes, origin, resolution, width, height):
    """D on the wavefront grid, shape (width, height), x-major as the snapshot indexes cells."""
    xs = origin[0] + np.arange(width) * resolution
    ys = origin[1] + np.arange(height) * resolution
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    D = np.full((width, height), np.inf)
    for cx, cy, yaw, hx, hy in boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = X - cx, Y - cy
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        np.minimum(D, np.maximum(np.abs(lx) - hx, np.abs(ly) - hy), out=D)
    return D


def bottleneck(D, a_mask, b_mask, hi, tol=2.5e-4):
    """Largest t <= hi at which one 8-connected component of {D > t} touches both masks.
    Returns -inf when the masks never share a component (one of them empty)."""
    def joined(t):
        lab, _n = ndimage.label(D > t, structure=EIGHT)
        la = np.unique(lab[a_mask & (lab > 0)])
        lb = np.unique(lab[b_mask & (lab > 0)])
        return np.intersect1d(la, lb, assume_unique=True).size > 0

    finite = D[np.isfinite(D)]
    if not a_mask.any() or not b_mask.any() or finite.size == 0:
        return -math.inf
    if joined(hi):
        return hi
    lo = float(finite.min()) - 1e-6                     # {D > lo} keeps every cell
    if not joined(lo):
        return -math.inf
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if joined(mid):
            lo = mid
        else:
            hi = mid
    return lo


def gap_width(env, goal_points, robot_half_extent, margin, snapshot=None):
    """(q, b, r): q in [0, 1], the bottleneck b in metres, and r the wavefront's inflation radius.

    goal_points: the s0-fixed goal samples [(x, y), ...] (eval_m3.sample_goal_points); their cells
    seed the goal side, as the opening test counts them. The robot side is the robot's region in the
    current snapshot. snapshot: a get_region_snapshot(..., include_region_cells=True) result for the
    current state, taken here when not given.
    """
    if snapshot is None:
        from namo.planners import get_region_snapshot
        snapshot = get_region_snapshot(env, goals_per_region=0, use_xml_goal=True, include_region_cells=True)
    cells = snapshot["region_cells"]
    w, h, res, origin = int(cells["width"]), int(cells["height"]), float(cells["resolution"]), cells["origin"]
    robot_id = robot_region_id(snapshot)
    a_mask = np.zeros((w, h), dtype=bool)
    if robot_id is not None:
        idx = np.asarray(cells["cells_by_region_id"].get(robot_id, []), dtype=np.int64)
        a_mask.ravel()[idx] = True                      # x-major: index = x * height + y
    b_mask = np.zeros((w, h), dtype=bool)
    for x, y in goal_points:
        i, j = int(round((x - origin[0]) / res)), int(round((y - origin[1]) / res))
        if 0 <= i < w and 0 <= j < h:
            b_mask[i, j] = True
    r = float(robot_half_extent) + float(margin)
    D = clearance_field(scene_boxes(env), origin, res, w, h)
    b = bottleneck(D, a_mask, b_mask, r)
    q = 0.0 if not math.isfinite(b) else min(max(b / r, 0.0), 1.0)
    return q, b, r


def robot_region_id(snapshot):
    """The snapshot's region id for its robot label (region_labels maps id -> label)."""
    want = snapshot["robot_label"]
    for rid, label in snapshot["region_labels"].items():
        if label == want:
            return int(rid)
    return None
