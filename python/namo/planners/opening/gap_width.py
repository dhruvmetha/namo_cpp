"""Gap width: a dense stand-in for MORE's grasp score (card EXP-2026-11-29-more-shaped-reward).

MORE's tree reward is 0.2 * clamp(q, 0, 1) + 1 when the target is graspable, with q the grasp
network's score of the target (arc-l/more mcts/push.py:60-69). That score rises as clutter around
the target clears, so a push that helps before the grasp is possible still earns up to 0.2. Our
MORE port (more_vendor.py NamoPushState.push_result) put the reachable goal-sample fraction in q's
place, which stays 0 or under 0.04 until the push opens.

Here q asks how large a robot could still meet the opening test. The opening test
(eval_m3.goal_open_pts) counts a goal point when the wavefront BFS from the robot's own cell
reaches a cell centre within the goal tolerance of it, and passes at max(1, ceil(0.2 n)) of the n
points (push_primitive_executor.cpp count_reachable_points; wavefront_planner.cpp:280-304). The
wavefront grows every obstacle box by r = max(robot half-extents) + tier-1 margin in the box's own
frame and blocks a cell whose centre lies inside a grown box (goal_tolerance_utils.hpp:16-45,
wavefront_grid.cpp:252-258), joins free cells 8-connected, and frees the robot's cell and its 3x3
neighbourhood when the robot's cell is blocked (wavefront_grid.cpp:386-410). The goal tolerance is
r as well. So with

    D(c) = min over obstacle boxes of max(|lx| - hx, |ly| - hy)

at cell centre c (lx, ly: c in the box frame; hx, hy: half-extents; negative inside), the cells
free for inflation t are {D > t}, and the test at inflation t passes when enough goal points have a
tolerance cell in the robot's component. t* is the largest t <= r at which it passes, and
q = clamp(t* / r, 0, 1). q = 1 exactly when the real test passes; below that, q measures how far
the doorway is from fitting the robot.

Grid: the wavefront's own, origin at the world bounds' lower corner, 1 cm cells, size truncated as
static_cast<int> (wavefront_grid.cpp:36-38), points mapped with floor (wavefront_grid.hpp:110-116).
No simulator call.
"""
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

RESOLUTION = 0.01        # WavefrontGrid::kResolution, wavefront_grid.hpp:66
EIGHT = np.ones((3, 3), dtype=bool)


def inflation_radius(config_path):
    """r = max(robot half-extents) + tier-1 margin, read as the C++ reads them: robot_size from the
    main config, the margin from wavefront_inflation.yaml next to it (config_manager.cpp), else the
    C++ default 1 mm (goal_tolerance_utils.hpp:14)."""
    import yaml
    cfg = yaml.safe_load(open(config_path))
    size = None
    stack = [cfg]
    while stack and size is None:
        node = stack.pop()
        if isinstance(node, dict):
            if "robot_size" in node:
                size = node["robot_size"]
            stack.extend(node.values())
    half = max(abs(float(v)) for v in size)
    side = Path(config_path).resolve().parent / "wavefront_inflation.yaml"
    if not side.exists():
        side = Path(config_path).parent / "wavefront_inflation.yaml"
    margin = 0.001
    if side.exists():
        margin = float(yaml.safe_load(open(side))["tier1"]["base_inflation_margin_m"])
    return half + margin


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


class Grid:
    """The wavefront grid for one scene: bounds never move, so build once per env."""

    def __init__(self, env):
        xmin, xmax, ymin, ymax = (float(v) for v in env.get_world_bounds())
        self.origin = (xmin, ymin)
        self.w = int((xmax - xmin) / RESOLUTION)
        self.h = int((ymax - ymin) / RESOLUTION)
        self.cx = xmin + (np.arange(self.w) + 0.5) * RESOLUTION
        self.cy = ymin + (np.arange(self.h) + 0.5) * RESOLUTION

    def cell(self, x, y):
        return (int(math.floor((x - self.origin[0]) / RESOLUTION)),
                int(math.floor((y - self.origin[1]) / RESOLUTION)))

    def clearance(self, boxes):
        X, Y = np.meshgrid(self.cx, self.cy, indexing="ij")
        D = np.full((self.w, self.h), np.inf)
        for cx, cy, yaw, hx, hy in boxes:
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = X - cx, Y - cy
            np.minimum(D, np.maximum(np.abs(c * dx + s * dy) - hx, np.abs(-s * dx + c * dy) - hy), out=D)
        return D

    def tolerance_cells(self, points, tol):
        """Per goal point, the flat indices of cells whose centre lies within tol (the C++ disk test)."""
        out = []
        for x, y in points:
            i0, i1 = self.cell(x - tol, y)[0], self.cell(x + tol, y)[0]
            j0, j1 = self.cell(x, y - tol)[1], self.cell(x, y + tol)[1]
            i0, j0 = max(0, i0), max(0, j0)
            i1, j1 = min(self.w - 1, i1), min(self.h - 1, j1)
            idx = []
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    if (self.cx[i] - x) ** 2 + (self.cy[j] - y) ** 2 <= tol * tol + 1e-12:
                        idx.append(i * self.h + j)
            out.append(np.asarray(idx, dtype=np.int64))
        return out


def gap_width(env, goal_points, r, grid=None, tol_cells=None):
    """(q, t_star): q in [0, 1] and the largest inflation t <= r at which the opening test passes.

    goal_points: the s0-fixed goal samples [(x, y), ...] (eval_m3.sample_goal_points). r: the
    wavefront inflation radius (inflation_radius). grid / tol_cells: reuse across states of one scene.
    """
    grid = grid or Grid(env)
    tol_cells = tol_cells if tol_cells is not None else grid.tolerance_cells(goal_points, r)
    need = max(1, math.ceil(0.2 * len(goal_points)))
    D = grid.clearance(scene_boxes(env))
    rp = env.get_observation()["robot_pose"]
    ri, rj = grid.cell(rp[0], rp[1])
    if not (0 <= ri < grid.w and 0 <= rj < grid.h) or len(goal_points) == 0:
        return 0.0, -math.inf

    def passes(t):
        free = D > t
        if not free[ri, rj]:
            free[max(0, ri - 1):ri + 2, max(0, rj - 1):rj + 2] = True
        lab, _n = ndimage.label(free, structure=EIGHT)
        comp = lab[ri, rj]
        reach = (lab == comp).ravel()
        return sum(bool(reach[c].any()) for c in tol_cells if c.size) >= need

    if passes(r):
        return 1.0, r
    lo = float(D[np.isfinite(D)].min()) - 1e-6 if np.isfinite(D).any() else -1.0
    if not passes(lo):
        return 0.0, -math.inf
    hi = r
    while hi - lo > 2.5e-4:
        mid = 0.5 * (lo + hi)
        if passes(mid):
            lo = mid
        else:
            hi = mid
    return min(max(lo / r, 0.0), 1.0), lo
