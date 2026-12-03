"""Record the verified two-cube Fetch demo as a captioned 55-second MP4."""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import persistent_fetch as driver
from demo_planner import plot_scene


ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scenes/two_cube_stance_seed6502/heldout_04.json"
PLAN = ROOT / "outputs/language_e2e_rules/20261126_110755_527333/plan.json"
FPS = 24
SIZE = (1280, 720)
TITLE = "Clearing Walking Routes with Fetch"
NAMES = "Caroline Xu and Angelica Bain"


def font(size):
    path = matplotlib.font_manager.findfont("DejaVu Sans")
    return ImageFont.truetype(path, size)


def make_card(picture, heading, caption):
    canvas = Image.new("RGB", SIZE, "#101d2b")
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 20), heading, font=font(36), fill="white")
    image = ImageOps.contain(picture.convert("RGB"), (1200, 530))
    canvas.paste(image, ((1280 - image.width) // 2, 75 + (530 - image.height) // 2))
    draw.multiline_text((640, 657), caption, anchor="mm", align="center",
                        font=font(25), fill="white", spacing=5)
    return canvas


def title_card():
    image = Image.new("RGB", SIZE, "#101d2b")
    draw = ImageDraw.Draw(image)
    draw.text((640, 302), TITLE, anchor="mm", font=font(54), fill="white")
    draw.text((640, 392), NAMES, anchor="mm", font=font(32), fill="#86e3ce")
    return image


def record_moves(out):
    original_trial = driver.floor_grasp_trial
    original_render = driver.render_scene
    moves = []

    def close_view(*args, **kwargs):
        kwargs["gif"] = True
        return original_render(*args, **kwargs)

    def filmed_trial(env, folder, *args, **kwargs):
        frames = []
        moves.append(frames)
        frame_dir = out / f"move_{len(moves)}"
        frame_dir.mkdir()

        def capture(stage):
            pixels = env.render()
            if hasattr(pixels, "detach"):
                pixels = pixels.detach().cpu().numpy()
            pixels = np.asarray(pixels)
            if pixels.ndim == 4:
                pixels = pixels[0]
            path = frame_dir / f"{len(frames):05d}.jpg"
            Image.fromarray(pixels).convert("RGB").save(path, quality=90)
            frames.append((path, stage))

        capture("start")
        kwargs["record"] = capture
        result = original_trial(env, folder, *args, **kwargs)
        capture("end")
        return result

    # This replays the successful south stance from the verified run.
    os.environ["FETCH_TEST_FORWARD_STANCE"] = "0"
    os.environ["FETCH_TEST_SOUTH_STANCE"] = "1"
    argv = ["persistent_fetch.py", "--scene", str(SCENE), "--plan", str(PLAN),
            "--output-root", str(out / "execution")]
    with (patch.object(driver, "floor_grasp_trial", filmed_trial),
          patch.object(driver, "render_scene", close_view),
          patch.object(sys, "argv", argv)):
        driver.main()

    result_path, = (out / "execution").glob("*/sequence_result.json")
    result = json.loads(result_path.read_text())
    if not result["success"] or len(moves) != 2:
        raise RuntimeError("Expected two verified relocations before making the video")

    initial = json.loads((result_path.parent / "scene.json").read_text())
    plot_scene(initial, out / "before.png")
    for i, action in enumerate(result["actions_observed"], 1):
        plot_scene(action["observed_scene"], out / f"after_{i}.png")
    return moves


def encode(out, moves, ffmpeg):
    partial = out / "encoding.mp4"
    final = out / "walking_access_demo.mp4"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
               "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(partial)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        def hold(image, seconds):
            data = image.tobytes()
            for _ in range(seconds * FPS):
                proc.stdin.write(data)

        def show_map(filename, heading, caption, seconds):
            with Image.open(out / filename) as image:
                hold(make_card(image, heading, caption), seconds)

        def show_motion(frames, heading, seconds):
            count = seconds * FPS
            previous = -1
            for i in range(count):
                index = round(i * (len(frames) - 1) / (count - 1))
                if index != previous:
                    path, stage = frames[index]
                    with Image.open(path) as image:
                        caption = f"Fetch simulation (time-compressed)  |  {stage}"
                        data = make_card(image, heading, caption).tobytes()
                    previous = index
                proc.stdin.write(data)

        try:
            hold(title_card(), 2)
            show_map("before.png", "A walking route for a person",
                     '"Please clear the bedside to door route."\n'
                     "Required walking width: 0.70 m. The planner selects two cube moves.", 12)
            show_motion(moves[0], "Fetch relocates the first cube", 12)
            show_map("after_1.png", "After the first placement",
                     "Bedside route: BLOCKED     |     North-side route: OPEN", 6)
            show_motion(moves[1], "Fetch places the second cube and retreats", 15)
            show_map("after_2.png", "Both walking routes are open",
                     "Bedside route: OPEN     |     North-side route: OPEN\n"
                     "Verified using the measured cube and robot positions.", 8)
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg could not finish the MP4")
    partial.rename(final)
    return final


def main():
    for path in (SCENE, PLAN):
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError) as exc:
            raise SystemExit("FFmpeg unavailable. Install imageio-ffmpeg in the project environment.") from exc

    # Check fonts and encoder before spending time on the simulation.
    title_card()
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"],
                                       stderr=subprocess.STDOUT, text=True)
    if "libx264" not in encoders:
        raise SystemExit("This FFmpeg installation lacks the libx264 encoder.")

    out = ROOT / "outputs/demo_footage" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Recording folder:", out, flush=True)
    moves = record_moves(out)
    print("Both moves verified. Encoding the MP4...", flush=True)
    print("Final MP4:", encode(out, moves, ffmpeg), flush=True)


if __name__ == "__main__":
    main()
