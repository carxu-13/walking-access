# Checkpoint 4 — execution-aware planning interface

Copy `planner.py` and `feasibility.py` into the root of `walking-access/`; copy `tests/test_execution_aware.py` into `walking-access/tests/`. This builds on Checkpoint 3 and **does not modify** `room_env.py` or `fetch_executor.py`.

From repository root:

```bash
python -m pip install numpy pytest
python -m pytest -q tests/test_pilot.py tests/test_checkpoint3.py tests/test_execution_aware.py
```

## Shared planning API

- `plan(scene, max_moves=2)` — accessibility-only; assumes geometric relocations succeed.
- `plan(scene, max_moves=2, feasibility_checker=check_action)` — execution-aware; checks each selected action from its immediate predecessor state.
- `unknown_checker` in `feasibility.py` is a safe placeholder; it returns `unknown`, never `feasible`.

The checker must return a dictionary:

```python
{
    'status': 'feasible',  # or 'infeasible', 'unknown'
    'reason': 'collision-free simulated motion found',
    'check_time_s': 0.12,
    'predicted_robot': {
        'id': 'fetch',
        'root_xyz_m': [0.65, 3.45, 0.0],
        'yaw_rad': 0.0,
        'footprint_size_m': [0.75, 0.75],
    }
}
```

Second actions receive the object state after the first predicted move **and** `predicted_robot`. Missing predicted terminal robot state means no two-action feasibility claim. For a feasible final action the checker can omit predicted robot, though that is less informative; real integration should return it. Unknown and timeout outcomes are rejected and logged, not silently accepted. Malformed checker results raise errors so integration failures are visible.

**Note:** Current tests use synthetic checkers, *not* Fetch feasibility. Physical execution and comparison results are not yet implemented. The `predicted_robot` contract is provisional; coordinate with Caroline on an actual simulator snapshot and action grasp/approach IDs. Placement generation still uses the initial parked footprint; updating robot footprint in successor states is used in checks, but candidate generation should also be extended for non-parked robot motion once the checker exists.
