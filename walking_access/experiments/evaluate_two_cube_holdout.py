"""Freeze ten two-cube scenes, then evaluate their plans in persistent ManiSkill."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
SEED = 6501
N = 10


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def centers(scene):
    # Ignore object names for duplicate detection, including the swapped pilot.
    return tuple(sorted(tuple(round(x * 1000) for x in obj["center_m"][:2])
                        for obj in scene["movable"]))


def sources():
    return {path.relative_to(ROOT).as_posix(): digest(path)
            for path in sorted((ROOT / "walking_access").rglob("*.py"))}


def freeze(args):
    template = json.loads(args.template.read_text())
    prior = sorted(args.dev.glob("pair_*/scene.json"))
    if len(prior) != 5:
        raise SystemExit(f"Expected five development scenes in {args.dev}, found {len(prior)}")
    used = {centers(template), *(centers(json.loads(p.read_text())) for p in prior)}
    rng = random.Random(SEED)
    cases = {}
    for i in range(1, N + 1):
        while True:
            # Sample on a 1 mm lattice in two separate bands near the pilot.
            low = [rng.randint(2580, 2720), rng.randint(520, 575)]
            high = [rng.randint(2580, 2720), rng.randint(655, 705)]
            pair = tuple(sorted((tuple(low), tuple(high))))
            if pair not in used:
                used.add(pair)
                break
        scene = json.loads(args.template.read_text())
        objs = {o["id"]: o for o in scene["movable"]}
        if set(objs) != {"cube", "cube2"}:
            raise ValueError("Expected cube and cube2")
        if i % 2 == 0:
            low, high = high, low
        for name, xy in zip(("cube", "cube2"), (low, high)):
            objs[name]["center_m"][:2] = [v / 1000 for v in xy]
        scene["scene_id"] = f"heldout_{i:02d}"
        cases[scene["scene_id"]] = scene
    args.scenes.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, scene in cases.items():
        path = args.scenes / (name + ".json")
        write(path, scene)
        hashes[name] = digest(path)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    write(args.scenes / "manifest.json", dict(seed=SEED, git_commit=rev,
          template_sha256=digest(args.template), source_sha256=sources(), scenes=hashes))
    print(f"Frozen {len(hashes)} scenes in {args.scenes}")


def evaluate(args):
    from walking_access.planning.planner import plan
    manifest = json.loads((args.scenes / "manifest.json").read_text())
    current_sources = sources()
    if current_sources != manifest["source_sha256"] and not args.allow_source_changes:
        raise SystemExit("Python sources changed since freeze. Restore the frozen versions "
                         "or pass --allow-source-changes to evaluate the saved scenes with current code.")
    scenes = manifest["scenes"]
    if len(scenes) != N:
        raise ValueError("Expected ten frozen scenes")
    for name, expected in scenes.items():
        if digest(args.scenes / (name + ".json")) != expected:
            raise ValueError(f"Frozen scene changed: {name}")
    out = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    write(out / "manifest.json", manifest)
    if current_sources != manifest["source_sha256"]:
        write(out / "run_source_sha256.json", current_sources)
    print(f"Results: {out.resolve()}", flush=True)
    rows = []
    for name in scenes:
        folder = out / name
        folder.mkdir()
        source = args.scenes / (name + ".json")
        row = dict(case=name, one_move_status="", two_move_status="", qualifies="",
                   execution="not_run", requested_after_first="", protected_after_first="",
                   requested_final="", protected_final="", verified="", reason="")
        try:
            for depth in (1, 2):
                result = plan(json.loads(source.read_text()), max_moves=depth)
                write(folder / f"plan_{depth}.json", result)
                row[("one_move_status", "two_move_status")[depth-1]] = result["status"]
            actions = result["actions"]
            row["qualifies"] = (row["one_move_status"] == "no_plan_within_candidates_and_depth"
                and result["status"] == "success" and len(actions) == 2
                and {a["object_id"] for a in actions} == {"cube", "cube2"})
            if row["qualifies"]:
                with (folder / "execution.log").open("w") as log:
                    proc = subprocess.run([sys.executable, "-m", "walking_access.simulation.persistent_fetch",
                        "--scene", str(source.resolve()), "--plan", str((folder / "plan_2.json").resolve()),
                        "--output-root", str((folder / "execution").resolve())], cwd=ROOT, stdout=log,
                        stderr=subprocess.STDOUT, timeout=args.timeout)
                row.update(execution="failed", verified=False)
                files = list((folder / "execution").glob("*/sequence_result.json"))
                if len(files) != 1:
                    raise ValueError(f"Expected one sequence_result.json, found {len(files)}; see execution.log")
                seq = json.loads(files[0].read_text())
                steps = seq.get("steps", [])
                for step, suffix in zip(steps, ("after_first", "final")):
                    routes = step["observed_routes"]
                    for route in ("requested", "protected"):
                        row[f"{route}_{suffix}"] = routes[route]
                row["verified"] = (proc.returncode == 0 and seq["success"] is True and
                    [s["action"]["object_id"] for s in steps] == [a["object_id"] for a in actions]
                    and all(row[k] is True for k in ("protected_after_first", "requested_final", "protected_final")))
                row["execution"] = "verified" if row["verified"] else "failed"
                row["reason"] = seq.get("reason", "") if row["verified"] else (seq.get("reason") or seq["status"])
        except Exception as exc:
            row.update(execution="error", reason=str(exc))
            if row["qualifies"] is True:
                row["verified"] = False
        rows.append(row)
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(name, row["qualifies"], row["execution"], row["reason"], flush=True)
    q = sum(r["qualifies"] is True for r in rows)
    v = sum(r["verified"] is True for r in rows)
    print(f"Qualified: {q}/{N}; verified executions: {v}/{q}" if q else f"Qualified: 0/{N}; no executions")
    print("Results:", out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "run"))
    p.add_argument("--template", type=Path, default=ROOT/"outputs/fetch_pair_v2/scene.json")
    p.add_argument("--dev", type=Path, default=ROOT/"outputs/two_cube_dev/20261125_235411")
    p.add_argument("--scenes", type=Path, default=ROOT/"scenes/two_cube_heldout_v1")
    p.add_argument("--output", type=Path, default=ROOT/"outputs/two_cube_heldout")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--allow-source-changes", action="store_true",
                   help="Run the frozen scenes with current code and record the actual source hashes.")
    args = p.parse_args()
    (freeze if args.mode == "freeze" else evaluate)(args)
