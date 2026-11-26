# Two-cube stance diagnostic

## Question

Can changing where Fetch stands recover a two-cube relocation plan that its arm checker rejected? In the frozen evaluation, all 10 scenes qualified as two-move problems and Fetch verified 7 of 10 sequences. The three failures occurred during articulated preflight for the **first** move. In every case, the solver exceeded its 1 mm position tolerance on a predicted lowering waypoint toward (2.77, 0.27) m. These failures occurred before pickup.

## Method

We replayed the saved scenes and plans in ManiSkill, keeping the destinations, IK tolerance, walking clearance, and execution checks fixed. We changed the order in which the executor considered nearby base stances. The geometry checker still chose a legal stance, so a 5 cm preference could produce a smaller shift or no shift. Fetch used a shared working stance for both pickups and retreated after final placement.

A preliminary forward preference produced no stance change across the four replays. In heldout_02, the tested forward offsets would have put the padded base footprint into the cube. We then tested a southward preference on the three original failures and on heldout_08, a previously successful comparison.

## Southward preference results

| Scene | Frozen result | Measured change in selected stance | Replay result |
|---|---|---|---|
| heldout_02 | Failed on move 1 | 5 cm south | Both moves verified. Base-to-first-destination distance decreased from 0.6635 to 0.6498 m. |
| heldout_06 | Failed on move 1 | 5 cm south | Move 1 still rejected during lowering preflight. Position error was 1.47 mm. |
| heldout_07 | Failed on move 1 | No change | Same lowering rejection and 1.21 mm error. This replay did not exercise an alternative stance. |
| heldout_08 | Both moves verified | 5 cm south | Both moves verified again. |

## Interpretation

The southward preference recovered **1 of the 3 original failures**. Only two of those three cases actually received a different stance. A changed stance made both relocations feasible in heldout_02, while moving closer in heldout_06 was insufficient. Base-to-goal distance alone cannot determine whether the arm can follow the full trajectory.

Report **7/10 verified on the frozen held-out evaluation** and **1/3 original failures recovered in this diagnostic** separately. Cases were selected after their outcomes were known. The experiment supports testing a bounded retry over distinct legal stances before pickup. Evaluate any resulting policy on newly frozen scenes.

## Evidence

[summary.csv](summary.csv) records paired outcomes and selected base shifts. Each case folder contains the replay scene and sequence result. The original frozen run is under `outputs/two_cube_heldout/20261126_101557_929994/`.
