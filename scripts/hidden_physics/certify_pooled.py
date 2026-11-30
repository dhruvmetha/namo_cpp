"""Tri-An's exact two-push certifier, copied verbatim so hidden-physics worlds are certified the same way.

Source: launcher-code-v2/scripts/pipeline/certify_keyhole_horizons.py of the frozen 600 campaign
(/common/users/shared/robot_learning/dm1487/namo/full_namo_sim/untimed/one_keyhole_frozen600_20260912_v1/),
sha256 3e14ce1c..., the file that produced 295 of the 300 two-push certificates. `_step_record` and
`certify_pooled_boundary` below are unchanged; only the module's other functions and its
compose_keyhole_modules import are left out. It stops at the first finish that opens from each setup.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Sequence

import namo_rl

CANONICAL_DEPTHS = 5
CANONICAL_MIN_REACHABLE_FRACTION = 0.2


def _step_record(result: Any, point_count: int, threshold: int) -> dict[str, Any]:
    info = dict(result.info or {})
    done = bool(result.done)
    return {
        "done": done,
        "opened": done and point_count >= threshold,
        "reachable_point_count": int(point_count),
        "failure_type": info.get("failure_type", ""),
        "failure_reason": info.get("failure_reason", ""),
        "collision_object": info.get("collision_object", ""),
        "wall_collision": str(info.get("wall_collision", "false")).lower() == "true",
    }


def certify_pooled_boundary(
    env: Any,
    boundary_objects: Sequence[str],
    target_samples: Sequence[Sequence[float]],
    *,
    xml_path: str,
    robot_goal: Sequence[float],
    target_region: str,
    config_path: str,
    primitive_data_dir: str,
    primitive_prefix: str = "1x_car_d5_",
    initial_state: Any | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Exact one-keyhole N/S over the fixed allowed pool, including A→B setups.

    This is certification, not a performance run: no ordering/pruning, call cap,
    or timing. Reuse the canonical reachable primitive enumeration and action
    construction. As in ``certify_gate``, a valid opener/setup must complete its
    push (``done``); failure states are not valid certification witnesses.
    For each initially reachable setup, one valid finisher proves membership
    in S; a negative requires checking every currently reachable pooled action.
    ``initial_state`` is the original pre-restore snapshot used by evaluation
    identity. The binding zeroes velocities on restore, so reading it back must
    not silently change the task's identity. Sweeps use that same restore rule.
    The second-stage action set is recomputed after each setup, not restricted
    to objects that were reachable initially. The original state is restored.
    """
    from types import SimpleNamespace
    from namo.strategies import PrimitiveGoalStrategy
    from namo.planners.opening.best_first_search import rank_first_pushes_h2, make_action
    from namo.planners.search_measurements import (
        content_digest, file_digest, runtime_fingerprints, state_record,
    )

    objects = sorted(set(boundary_objects))
    samples = [[float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0]
               for p in target_samples]
    if not objects or not samples:
        raise ValueError("certification requires a nonempty fixed boundary pool and target")
    points = [p[:2] for p in samples]
    threshold = max(1, math.ceil(CANONICAL_MIN_REACHABLE_FRACTION * len(points)))
    initial = initial_state if initial_state is not None else env.get_full_state()
    planner = SimpleNamespace(prim=PrimitiveGoalStrategy(
        data_dir=primitive_data_dir, primitive_prefix=primitive_prefix,
        max_push_steps=CANONICAL_DEPTHS), scorer=None)
    problem = dict(xml_sha256=file_digest(xml_path), initial_state=state_record(initial),
                   target_samples=samples, target_region=target_region,
                   boundary_objects=objects, object_scope="boundary_pool")
    base = dict(schema_version=1, certification_version="pooled_completed_push_h2_v1",
        problem_id=content_digest(problem), xml_path=xml_path, xml_sha256=problem["xml_sha256"],
        initialized_state_digest=content_digest(problem["initial_state"]),
        boundary_objects=objects, object_scope="boundary_pool", target_region=target_region,
        target_samples=samples, target_point_threshold=threshold,
        certification_source_sha256=file_digest(__file__),
        runtime_fingerprints=runtime_fingerprints(config_path, primitive_data_dir,
                                                primitive_prefix, namo_rl.__file__),
        measurement=dict(record_statistics=True, record_timing=False),
        valid_action_requires_done=True, evaluation_budget_is_not_certification_budget=True)

    def pool(state, horizon):
        candidates = rank_first_pushes_h2(planner, env, robot_goal, xml_path, state, horizon,
            restrict_obj=tuple(objects), score=False, region_samples=samples)
        return sorted(candidates, key=lambda item: (item[0], item[1].edge_idx, item[1].depth))

    def action_id(item):
        return [item[0], int(item[1].edge_idx), int(item[1].depth)]

    def step(item):
        result = env.step(make_action(item[0], item[1]))
        count = int(env.count_reachable_points(points)[0])
        return dict(action=action_id(item), **_step_record(result, count, threshold))

    try:
        env.set_full_state(initial)
        base["restored_start_state_digest"] = content_digest(state_record(env.get_full_state()))
        initial_count = int(env.count_reachable_points(points)[0])
        base["initial_reachable_point_count"] = initial_count
        if initial_count >= threshold:
            return dict(base, status="initially_open", complete=False,
                        N=None, S=None, horizon=None, difficulty=None, expected_trials=None)
        roots = pool(initial, 2)
        root_records, closed_states = [], {}
        for index, item in enumerate(roots):
            env.set_full_state(initial)
            record = step(item)
            record["state_after_digest"] = content_digest(state_record(env.get_full_state()))
            root_records.append(record)
            if record["done"] and not record["opened"]:
                closed_states[index] = env.get_full_state()
            if on_progress:
                on_progress(dict(phase="onepush", completed=index + 1, total=len(roots)))
        direct = [record["action"] for record in root_records if record["opened"]]
        setups, finishing_calls = [], 0
        if not direct:
            for index, record in enumerate(root_records):
                if index not in closed_states:
                    record["setup"] = False
                    record["setup_reason"] = "first_push_not_completed"
                    continue
                state = closed_states[index]
                finishers = pool(state, 1)
                trials, witness = [], None
                for item in finishers:
                    env.set_full_state(state)
                    trial = step(item)
                    trials.append(trial)
                    if trial["opened"]:
                        witness = trial
                        break
                finishing_calls += len(trials)
                record.update(setup=witness is not None, finisher_evidence=dict(
                    candidate_count=len(finishers), tested_count=len(trials),
                    candidate_ids_sha256=content_digest([action_id(item) for item in finishers]),
                    trials_sha256=content_digest(trials),
                    failure_counts=dict(Counter(t["failure_reason"] or t["failure_type"] or "closed"
                                                for t in trials if not t["opened"])),
                    negative_exhaustive=witness is None and len(trials) == len(finishers),
                    witness=witness))
                if witness is not None:
                    setups.append(record["action"])
                if on_progress:
                    on_progress(dict(phase="setups", completed=index + 1, total=len(roots),
                                     verified_setups=len(setups), finishing_calls=finishing_calls))
        n, s = len(roots), len(direct) if direct else len(setups)
        horizon = 1 if direct else 2 if setups else None
        difficulty = ("easy" if n + 1 <= 3 * (s + 1) else
                      "medium" if n + 1 <= 15 * (s + 1) else "hard") if s else None
        return dict(base, status="certified" if s else "no_valid_solution_within_h2", complete=True,
            N=n, S=s, S_kind="direct_openers" if direct else "two_push_setups", horizon=horizon,
            difficulty=difficulty, expected_trials=(n + 1) / (s + 1) if s else None,
            expected_trials_fraction=dict(numerator=n + 1, denominator=s + 1) if s else None,
            initial_candidates_by_object=dict(Counter(item[0] for item in roots)),
            direct_openers=direct, valid_setups=setups, root_evidence=root_records,
            onepush_calls=n, finishing_calls=finishing_calls, total_calls=n + finishing_calls,
            no_solution_scope=None if s else "fixed initial state, allowed boundary pool, completed pushes, horizon <= 2")
    finally:
        env.set_full_state(initial)


