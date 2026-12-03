# Walking-access evaluation: single-move candidate selection

Evaluation date: November 23, 2026

## Main finding

On 20 saved evaluation scenes, the first-candidate geometry baseline completed the full task in 17 cases (85%). Simulation-based candidate retries completed it in all 20 cases (100%), using 29 total attempts instead of 20. The observed improvement was 15 percentage points.

All three baseline failures successfully placed the cube but failed during Fetch's base retreat. These results show why verifying object placement alone is insufficient for this route-clearing task.

## Experiment scope

- One room with fixed furniture and one movable cube.
- Evaluation varies initial cube position, not room layout or object type.
- Scene generator configured with seed `20261123`, 20 scenes, x range [2.20, 3.00] m and y range [0.42, 0.68] m.
- Generator excludes positions within 0.03 m of development positions or previously selected evaluation positions.
- Geometry selection requires a legal footprint, blocked requested route, accessible protected route, and an available geometric one-move plan. Fetch execution success is not a scene-selection criterion.
- Walking width: 0.70 m; grid resolution: 0.05 m.
- Fetch is initialized at a nearby working stance. Navigation from its original parked position is outside this evaluation.
- Execution supports one relocation per plan. Multiple attempts are alternative single-move trials, not a multi-move plan.
- Each attempt starts from a fresh simulation.

The scene-generation manifest and saved JSON files are the authoritative record of the actual inputs. The settings above describe the prescribed generation protocol; input hashes and code-version consistency still need to be verified across the two runs.

## Methods

**First-candidate baseline:** select the lowest-cost geometric route-clearing action and execute it once. Do not retry after failure.

**Simulation retry:** test geometric candidates in cost order using the simulated executor, rejecting failed candidates and stopping at an accepted success or five checks. Unknown checker outcomes stop the search rather than being treated as established infeasibility.

A candidate's cost is object displacement, not robot travel distance. A checker rejection means the tested execution policy failed; it does not prove that every possible robot trajectory would fail.

## Commands

Run from the repository root in the working Python 3.11 environment.

```bash
python -m walking_access.experiments.evaluate_pilot \
  --scene-dir scenes/evaluation_v1 \
  --execute --max-moves 1 \
  --output-root outputs/evaluation_baseline

python -m walking_access.experiments.evaluate_pilot \
  --scene-dir scenes/evaluation_v1 \
  --execute --max-moves 1 \
  --retry-candidates --max-attempts 5 \
  --output-root outputs/evaluation_retry
```

Neither command requests GIF recording. The evaluator default timeout is 900 seconds per execution attempt.

## Raw result locations

Paths are relative to the repository root:

- Baseline: `outputs/evaluation_baseline/20261123_162431_761015/`
- Retry: `outputs/evaluation_retry/20261123_162928_127501/`
- Evaluation inputs: `scenes/evaluation_v1/`
- Generation manifest: `scenes/evaluation_v1.manifest.json`

Preserve each complete run directory, including `summary.csv`, `summary.json`, `run_config.json`, per-case scenes and plans, `attempts.json`, execution logs, and relocation results. Keep failed attempts.

## Success definition

Overall task success requires successful placement/release, successful base retreat, and measured final accessibility of both requested and protected routes, as accepted by the current executor and checker. Geometric planner status `success` alone does not establish executed task success.

Blank final-route fields in a failed run mean the final route result was not reported; they must not be interpreted as a measured blocked route.

## Aggregate results

| Metric | First candidate only | Simulation retries |
| --- | ---: | ---: |
| Overall task success | 17/20 (85%) | 20/20 (100%) |
| Placement success in reported final attempt | 20/20 | 20/20 |
| Successful retreat and verified final routes | 17/20 | 20/20 |
| Total simulation attempts | 20 | 29 |
| Mean attempts per scene | 1.00 | 1.45 |
| Mean checker time per scene | 14.21 s | 18.98 s |

Retry improved observed success by 15 percentage points, using nine extra attempts. Mean recorded checker time increased by approximately 4.77 seconds per scene. Time includes attempted rollouts and process overhead, including failed trials; it is not simulated robot motion time or total evaluation wall time. Separate runs and shared-machine load can affect timing.

The retry summary reports the selected/final attempt for placement and retreat. It does not imply that every rejected attempt successfully placed the object.

## Baseline failures and recoveries

| Case | Baseline destination (m) | Baseline failure | Accepted retry attempt | Baseline selected displacement (m) | Retry selected displacement (m) | Increase (cm) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| eval_004 | [2.27, 0.27] | Base drift exceeded retreat tolerance | 3 | 0.329730 | 0.436946 | 10.72 |
| eval_005 | [2.27, 0.27] | Base drift exceeded retreat tolerance | 4 | 0.260628 | 0.489721 | 22.91 |
| eval_019 | [2.27, 0.27] | Base drift exceeded retreat tolerance | 5 | 0.237881 | 0.515158 | 27.73 |

The supplied baseline attempt records confirm placement success, retreat failure, and checker status `infeasible` for all three. They use grasp `top_down_v1` and approach `nearby_stance_v1`.

The common destination suggests a placement/working-stance/retreat interaction worth investigating. The available records do not establish the mechanical cause of the drift, or prove that this destination always fails. Do not attribute it to a collision without inspecting contact and trajectory evidence.

The full retry histories confirm that all three recovered cases ultimately selected destination **[2.27, 1.02] m**. Each accepted attempt passed placement, retreat, and both final route checks.

### Retry sequence

| Case | Attempt | Destination (m) | Outcome |
| --- | ---: | --- | --- |
| eval_004 | 1 | [2.27, 0.27] | Placement passed; base retreat drift exceeded tolerance |
| eval_004 | 2 | [2.52, 0.27] | Placement passed; base retreat drift exceeded tolerance |
| eval_004 | 3 | [2.27, 1.02] | Complete task passed |
| eval_005 | 1 | [2.27, 0.27] | Placement passed; base retreat drift exceeded tolerance |
| eval_005 | 2 | [2.02, 0.27] | IK did not find an accurate pose solution |
| eval_005 | 3 | [2.52, 0.27] | Placement IK rejected a transport waypoint |
| eval_005 | 4 | [2.27, 1.02] | Complete task passed |
| eval_019 | 1 | [2.27, 0.27] | Placement passed; base retreat drift exceeded tolerance |
| eval_019 | 2 | [2.52, 0.27] | Placement IK rejected a lowering waypoint |
| eval_019 | 3 | [2.02, 0.27] | IK did not find an accurate pose solution |
| eval_019 | 4 | [2.27, 0.02] | Tracking stalled with furniture contact |
| eval_019 | 5 | [2.27, 1.02] | Complete task passed |

Across the retry run's nine rejected attempts, four failed the base-retreat drift guard, four failed IK accuracy checks, and one stalled with furniture contact. These are observed failure categories, not proofs of global infeasibility. In particular, the two placement-IK failures report position residuals of 1.46 mm and 1.41 mm: rejection reflects the configured solver acceptance criteria, not evidence that the destinations are fundamentally unreachable. The generic IK message saying “no motion sent” refers to the failed command; it does not establish that the entire attempt contained no earlier motion.

No contact pair is given in the supplied attempt summary, so the furniture-contact failure is not attributed to a specific robot link or obstacle. The shared successful destination is an outcome of search in these scenes, not a location to hardcode for future scenes.

## Observed success by attempt budget

This table is reconstructed from successful attempt indices in the existing retry run. It is a prefix analysis of that run, not five independently executed experiments.

| Maximum attempts | Successful scenes | Success rate |
| ---: | ---: | ---: |
| 1 | 17/20 | 85% |
| 2 | 17/20 | 85% |
| 3 | 18/20 | 90% |
| 4 | 19/20 | 95% |
| 5 | 20/20 | 100% |

## Interpretation and limitations

The results support evaluating the complete relocation-and-retreat operation when selecting a placement. Shorter geometric object moves did not always produce successful complete executions, while more distant alternatives recovered three failures.

This is simulation-based candidate selection with resets, not online recovery from a failed physical state. The successful rollout also provides the acceptance evidence; there is no separate independent post-selection execution trial here.

These are 20 new object positions within a narrow region of one room. They do not establish performance on new room layouts, multiple objects, two-move execution, or arbitrary natural-language tasks. Scenes are conditioned on having a geometric one-move solution, so the success rate is conditional on that benchmark selection.

There is one recorded run per method per scene. No claim of statistical significance or universal reliability is made. Current runtime guards and success checks are not a comprehensive collision-free guarantee, and final protected-route accessibility does not establish continuous accessibility throughout robot movement.

## Next steps

1. Verify matching per-case input hashes in both `run_config.json` files and record the code commit used. The evaluator hash alone does not cover controller or planner changes.
2. Archive both complete raw result directories and commit the compact summaries, these notes, and scene inputs.
3. Preserve the reviewed retry histories for eval_004, eval_005, and eval_019 alongside the comparison. If investigating causes, inspect detailed relocation reports and contact/trajectory evidence without altering this completed evaluation.
4. Use the existing attempt records to prepare success-versus-budget and timing comparisons. Avoid unnecessary reruns just to reproduce already saved metrics.
5. If improving retreat behavior using these failures, label subsequent results as tuned on evaluation_v1 and create a separate evaluation set for the revised system.

## Provenance status

- Aggregate statistics: calculated from the two supplied 20-row summary CSVs.
- Baseline failure details: confirmed by supplied baseline `attempts.json` records for eval_004, eval_005, and eval_019.
- Retry intermediate histories: reviewed from the supplied complete records for eval_004, eval_005, and eval_019; destinations and failure categories recorded above.
- Cross-run scene hash comparison: pending verification.
- Exact Git commit and uncommitted changes at execution: not supplied.
