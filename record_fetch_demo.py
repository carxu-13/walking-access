"""Record both Fetch moves and the measured route maps for the demo."""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

import persistent_fetch as driver
from demo_planner import plot_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/demo_footage"))
    args = parser.parse_args()

    out = args.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Recording folder:", out.resolve(), flush=True)

    # Replay the successful initial stance for heldout_04.
    os.environ["FETCH_TEST_FORWARD_STANCE"] = "0"
    os.environ["FETCH_TEST_SOUTH_STANCE"] = "1"

    original_trial = driver.floor_grasp_trial
    original_render = driver.render_scene
    move_count = 0

    def close_view(*args, **kwargs):
        kwargs["gif"] = True  # Select the existing close-up room camera.
        return original_render(*args, **kwargs)

    def filmed_trial(env, folder, *args, **kwargs):
        nonlocal move_count
        move_count += 1
        frames = []

        def capture(stage):
            pixels = env.render()
            if hasattr(pixels, "detach"):
                pixels = pixels.detach().cpu().numpy()
            pixels = np.asarray(pixels)
            if pixels.ndim == 4:
                pixels = pixels[0]
            frame = Image.fromarray(pixels).convert("RGB")
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))

        capture("start")
        kwargs["record"] = capture
        result = original_trial(env, folder, *args, **kwargs)
        capture("end")

        path = out / f"move_{move_count}.gif"
        frames[0].save(
            path, save_all=True, append_images=frames[1:],
            duration=75, loop=0, optimize=False,
        )
        print("Saved:", path, flush=True)
        return result

    argv = [
        "persistent_fetch.py", "--scene", str(args.scene),
        "--plan", str(args.plan), "--output-root", str(out / "execution"),
    ]
    with (
        patch.object(driver, "floor_grasp_trial", filmed_trial),
        patch.object(driver, "render_scene", close_view),
        patch.object(sys, "argv", argv),
    ):
        driver.main()

    result_path, = (out / "execution").glob("*/sequence_result.json")
    result = json.loads(result_path.read_text())
    if not result["success"] or move_count != 2:
        raise RuntimeError("Expected two verified relocations before generating maps")

    initial = json.loads((result_path.parent / "scene.json").read_text())
    plot_scene(initial, out / "before.png")
    for index, action in enumerate(result["actions_observed"], 1):
        plot_scene(action["observed_scene"], out / f"after_move_{index}.png")

    print("Verified two moves. GIFs and route maps:", out.resolve(), flush=True)


if __name__ == "__main__":
    main()
