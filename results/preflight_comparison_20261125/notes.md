# Fetch preflight comparison on 20 single-cube scenes

Adding an articulated arm and payload check before pickup saved five candidate simulation runs across 20 fixed scenes. Both configurations cleared the requested walking route and preserved the protected route in all 20 independent final executions. The added check increased total planning time by 35.6 seconds on this run.

## Setup

Both configurations used the same scenes, one-relocation planner, candidate retries, and simulated Fetch executor. Base preflight checked the nearby working stance and retreat geometry. Articulated preflight also checked a predicted joint trajectory for reachability and collisions involving Fetch and the carried cube. Both executors checked the commanded transport and lowering trajectory after lifting the cube.

A **selection rollout** is a simulation started to test one candidate destination. Once a candidate passed selection, the evaluator reset the simulator and executed that action again. The final success count comes from those fresh executions. Planning times cover selection and exclude the independent final executions.

## Results

| Metric | Base preflight | Base + articulated preflight |
|---|---:|---:|
| Independent final successes | 20/20 | 20/20 |
| Selection rollouts | 29 | 24 |
| Candidates rejected before rollout | 0 | 5 |
| Total planning time | 314.9 s | 350.5 s |

The articulated check reduced selection rollouts by 17.2% and increased planning time by 11.3%. All five saved rollouts came from two scenes. The other 18 scenes used the same number of rollouts under both configurations.

## What the early check caught

| Scene | Rollouts, base → articulated | Matched evidence |
|---|---:|---|
| `eval_005` | 4 → 2 | At (2.02, 0.27) m, both methods reported that inverse kinematics (IK) could not find an accurate pose. At (2.52, 0.27) m, both reported a transport waypoint outside the IK tolerance. |
| `eval_019` | 5 → 2 | Both methods reported a lowering IK failure at (2.52, 0.27) m and an accurate-pose IK failure at (2.02, 0.27) m. At (2.27, 0.02) m, both flagged the south wall. The early screen flagged the gripper during lowering. The base rollout's after-lift check flagged the left finger on the commanded transport path before transport began. |

Every early rejection corresponded to a candidate that failed in the paired base rollout. The four IK failures describe the solver and tolerance used here. The wall case establishes agreement on the obstacle, with different predicted links and phases. Candidate retries allowed both methods to find a successful alternative in each scene.

## Files

- [Base preflight summary](base_preflight.csv) and [articulated preflight summary](articulated_preflight.csv) contain one row per scene. Compare `final_success`, `simulation_rollout_count`, and `planning_time_s` by case ID.
- For `eval_005`, match destination IDs between the [early checks](eval_005/articulated_preflights.json) and [base rollout attempts](eval_005/base_attempts.json).
- For `eval_019`, use the [early checks](eval_019/articulated_preflights.json) and [base rollout attempts](eval_019/base_attempts.json).

The original Rivanna runs are under `outputs/preflight_comparison/20261125_232315/`. Paths inside the CSV and JSON files refer to those original outputs.
