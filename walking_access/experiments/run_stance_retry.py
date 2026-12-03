"""Try a second initial Fetch stance after a first-action preflight rejection."""
import argparse
import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from walking_access.simulation.room_env import configure_working_stance

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text())


def first_action_rejected(result, run_dir):
    actions = result.get("actions_observed", [])
    if result.get("success") is not False or len(actions) != 1:
        return False
    action = actions[0]
    if (action.get("index") != 1 or action.get("success") is not False
            or action.get("failure_stage") != "articulated preflight"):
        return False
    path = run_dir / "action_01" / "articulated_preflight.json"
    return path.is_file() and read_json(path).get("status") == "rejected"


def run(args, out, summary):
    scene = read_json(args.scene)
    actions = read_json(args.plan)["actions"]
    first = actions[0]
    scene["movable"].sort(key=lambda obj: obj["id"] != first["object_id"])
    attempts = summary["attempts"]

    for mode in ("default", "south"):
        os.environ["FETCH_TEST_FORWARD_STANCE"] = "0"
        os.environ["FETCH_TEST_SOUTH_STANCE"] = "1" if mode == "south" else "0"
        preview = configure_working_stance(
            deepcopy(scene), first["destination_xy_m"], len(actions) == 1
        )
        xy = preview["selected_xy_m"]
        if attempts and math.dist(xy, attempts[0]["xy_m"]) <= 1e-6:
            return "duplicate_stance"

        folder = out / mode
        folder.mkdir()
        entry = {"stance": mode, "xy_m": xy}
        attempts.append(entry)
        print(f"Trying {mode} stance at {xy}", flush=True)
        with (folder / "execution.log").open("w") as log:
            proc = subprocess.run(
                [sys.executable, "-m", "walking_access.simulation.persistent_fetch",
                 "--scene", str(args.scene.resolve()), "--plan", str(args.plan.resolve()),
                 "--output-root", str(folder.resolve())],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
        entry["returncode"] = proc.returncode
        paths = list(folder.glob("*/sequence_result.json"))
        if len(paths) != 1:
            entry["log"] = str((folder / "execution.log").resolve())
            return "missing_or_ambiguous_result"

        path = paths[0]
        result = read_json(path)
        entry["sequence_result"] = str(path.resolve())
        actual = read_json(path.parent / "scene.json")["robot"]["root_xyz_m"][:2]
        if math.dist(xy, actual) > 1e-6:
            return "stance_preview_mismatch"
        if proc.returncode == 0 and result.get("success") is True:
            summary["success"] = True
            return "verified_sequence"

        entry["reason"] = result.get("reason")
        if proc.returncode == 0 or not first_action_rejected(result, path.parent):
            return "failure_outside_retry_scope"

    return "first_action_rejected_at_both_stances"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/stance_retry"))
    args = parser.parse_args()
    out = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    summary = {"success": False, "attempts": []}
    print("Results folder:", out.resolve(), flush=True)
    try:
        summary["stop"] = run(args, out, summary)
    except Exception as exc:
        summary.update(stop="runner_error", error=str(exc))
        raise
    finally:
        text = json.dumps(summary, indent=2)
        (out / "stance_result.json").write_text(text + "\n")
        print(text, flush=True)
    return 0 if summary["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
