# Development evaluation: first geometric candidate

## Command
python -m walking_access.experiments.evaluate_pilot --execute --max-moves 1

## Raw results
outputs/development_batch/20261123_161434_052746

## Method
The geometry planner selects a single relocation that is predicted to
clear the requested route while preserving the protected route.
Fetch attempts that candidate once. Failed execution does not trigger
selection of another candidate.

Planner success and execution success are recorded separately.

## Results
- 6 of 7 relocation cases reported completed execution.
- cube_x2.45_y0.65 failed execution.
- 7 simulation attempts total.
- The failed case selected destination [2.52, 1.02].
- Confirm overall_success in summary.csv when calculating task success.

Control cases behaved as expected:
- already_clear: no move needed.
- protected_blocked: rejected because the protected route starts blocked.
- no_destination: no plan within the candidate set and search depth.

## Comparison with simulation retries
Retry run: outputs/development_batch/20261123_160652_419520

The retry method succeeded on all 7 relocation cases using 8 attempts.
For cube_x2.45_y0.65, it accepted a second candidate after the first failed.
Selected displacement increased from approximately 0.3766 m to 0.3864 m.

The baseline failure reason should be taken from its execution log or
relocation_result.json; the console output alone does not identify it.

## Scope and limitations
These are development cases used during debugging, not held-out evaluation.
Fetch starts near the object; navigation to the working stance is not tested.
Execution supports one relocation.
Each retry starts from a fresh simulation, rather than recovering from the
physical state left by a failed attempt.
Success is defined by the implemented placement, retreat, and route checks;
it is not a comprehensive collision-free guarantee.
EOF