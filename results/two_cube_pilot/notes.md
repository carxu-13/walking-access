# Two-cube relocation in one Fetch simulation

Fetch cleared the requested walking route by relocating two floor cubes in a single ManiSkill episode. The fixture required two moves under the planner's configured candidate regions. Both cubes were reachable from a shared nearby working stance.

The executor kept both cubes and Fetch in the same simulator between actions. The second relocation started from the measured robot and object state after the first release. Before carrying each cube, the executor checked its commanded transport and lowering trajectory.

## Observed sequence

| Completed action | Cube destination (world x, y) | Verified lift | Requested route | Protected route |
|---|---|---:|---|---|
| Place `cube` and retreat the gripper | (2.77, 0.27) m | 12.0 cm | Blocked | Open |
| Place `cube2`, retreat the gripper, and back Fetch away | (2.67, 0.27) m | 11.9 cm | Open | Open |

Both placements passed verification. The requested route could remain blocked after the first move. The protected route had to be open at each completed action, and both routes had to be open after the final base retreat. The recorded sequence status was `success`.

This is one successful simulated sequence on one layout. It demonstrates state continuity across two relocations from a shared working stance. Reliability across other layouts and navigation between separate manipulation stances require further evaluation.

## Files

- [scene.json](scene.json) records the execution scene and configured starting stance.
- [plan.json](plan.json) records the ordered actions and intended destinations.
- [sequence_result.json](sequence_result.json) records the action outcomes, observed route status, and final scene.

The original Rivanna run is under `outputs/persistent_fetch/20261125_232108_321546/`.
