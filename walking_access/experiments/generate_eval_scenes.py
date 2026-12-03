import copy
import json
import math
import random
from pathlib import Path

from walking_access.planning.accessibility import check_routes
from walking_access.planning.placements import footprint_valid
from walking_access.planning.planner import plan
from walking_access.simulation.room_env import make_layout

SEED = 20261123
COUNT = 20
OUTPUT = Path("scenes/evaluation_v1")

# Fixed sampling region in the lane south of the bed.
X_RANGE = (2.20, 3.00)
Y_RANGE = (0.42, 0.68)

# Exclude positions close to cases used during development.
DEVELOPMENT_POSITIONS = [
    (2.65, 0.55),
    *[(x, y) for x in (2.45, 2.85) for y in (0.45, 0.55, 0.65)],
]
MIN_SEPARATION = 0.03  # metres


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"{OUTPUT} already exists. Keep it unchanged for evaluation."
        )

    rng = random.Random(SEED)
    template = make_layout("initial")
    accepted = []
    sampled_positions = []
    rejected = {}

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for draw in range(1, 10001):
        xy = [
            round(rng.uniform(*X_RANGE), 4),
            round(rng.uniform(*Y_RANGE), 4),
        ]

        previous = DEVELOPMENT_POSITIONS + sampled_positions
        if any(math.dist(xy, p) < MIN_SEPARATION for p in previous):
            reject("too_close_to_existing_position")
            continue

        scene = copy.deepcopy(template)
        cube = next(o for o in scene["movable"] if o["id"] == "cube")
        cube["center_m"][:2] = xy

        legal, reason = footprint_valid(scene, "cube", xy)
        if not legal:
            reject("invalid_footprint")
            continue

        routes = check_routes(scene)["routes"]
        if routes["requested"]["accessible"]:
            reject("requested_already_clear")
            continue
        if not routes["protected"]["accessible"]:
            reject("protected_blocked")
            continue

        geometric_plan = plan(scene, max_moves=1)
        if (
            geometric_plan["status"] != "success"
            or len(geometric_plan["actions"]) != 1
        ):
            reject("no_geometric_one_move_plan")
            continue

        name = f"eval_{len(accepted) + 1:03d}"
        scene["scene_id"] = name
        scene["layout"] = name
        accepted.append(scene)
        sampled_positions.append(xy)

        if len(accepted) == COUNT:
            break

    if len(accepted) != COUNT:
        raise RuntimeError(
            f"Only generated {len(accepted)}/{COUNT} scenes. "
            "No files were written."
        )

    OUTPUT.mkdir(parents=True)
    for scene in accepted:
        path = OUTPUT / f"{scene['scene_id']}.json"
        path.write_text(json.dumps(scene, indent=2))

    manifest = {
        "seed": SEED,
        "count": COUNT,
        "draws": draw,
        "x_range_m": X_RANGE,
        "y_range_m": Y_RANGE,
        "minimum_separation_m": MIN_SEPARATION,
        "excluded_development_positions": DEVELOPMENT_POSITIONS,
        "selection": [
            "legal cube footprint",
            "requested route initially blocked",
            "protected route initially clear",
            "geometric one-move plan exists",
        ],
        "execution_used_for_selection": False,
        "rejected_counts": rejected,
        "scenes": [
            {
                "file": f"{scene['scene_id']}.json",
                "cube_xy_m": xy,
            }
            for scene, xy in zip(accepted, sampled_positions)
        ],
    }

    # Keep metadata outside the directory containing scene JSON files.
    OUTPUT.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(f"Saved {COUNT} scenes to {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()