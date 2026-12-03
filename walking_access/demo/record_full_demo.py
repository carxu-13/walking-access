"""Generate the final 60-second research demo from saved Fetch footage.

python -m walking_access.demo.record_full_demo
python -m walking_access.demo.record_full_demo --preview-only

Default final cut uses the actual scene, generated or supplied plan, and a
restyled animated walker on the final planned A* path. --walker-video preserves
an optional external ending. Legacy --style concise/detailed also support fresh
recording using the unchanged persistent Fetch controller.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

from walking_access.demo.demo_visuals import (create_storyboard, motion_card, create_walker_frames,
                          compact_storyboard, compact_walker_frames)
from walking_access.planning.language_interface import ClarificationNeeded, interpret_goal
from walking_access.planning.planner import plan as geometric_plan
from walking_access.planning.scene_adapter import load_scene

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = ROOT / "scenes/two_cube_stance_seed6502/heldout_04.json"
FPS = 24
SIZE = (1280, 720)
DEFAULT_INSTRUCTION = "Please clear the bedside to door route."

# Condensed video for the course demo: 52 seconds, with a 2-second title.
CONCISE_TIMELINE = (
    ("title", 2), ("room", 6), ("grid", 6), ("move_1", 12),
    ("after_1", 3), ("move_2", 12), ("after_2", 4), ("walker", 7),
)


def load_inputs(scene_path, plan_path, instruction, backend, output):
    scene = load_scene(scene_path)
    try:
        goal = interpret_goal(instruction, scene, backend=backend)
    except ClarificationNeeded as exc:
        raise ValueError(f"Instruction needs clarification: {exc}") from exc
    if plan_path is None:
        selected = geometric_plan(scene, max_moves=2)
        origin = "fresh accessibility-only geometric plan"
    else:
        selected = json.loads(Path(plan_path).read_text())
        origin = f"existing plan: {plan_path}"
    if selected.get("status") != "success" or len(selected.get("actions", [])) != 2:
        raise ValueError("This two-cube demo requires a successful plan of exactly two moves")
    for action in selected["actions"]:
        if action.get("object_id") not in {o["id"] for o in scene["movable"]}:
            raise ValueError(f"Unknown object in plan: {action.get('object_id')}")
        if len(action.get("destination_xy_m", [])) != 2:
            raise ValueError("Every action must contain a 2D destination")
    output.mkdir(parents=True,exist_ok=True)
    (output / "plan_used.json").write_text(json.dumps(selected, indent=2))
    (output / "structured_goal.json").write_text(json.dumps(goal, indent=2))
    print("Plan origin:", origin, flush=True)
    print("Actions:", selected["actions"], flush=True)
    return scene, goal, selected


def record_moves(scene_path, plan_path, out):
    """Original verified single-process persistent Fetch rollout, unchanged.

    Returns indexed JPEG frames and observed scene states from that rollout.
    """
    # Lazy import keeps --preview-only usable on a laptop without ManiSkill.
    from walking_access.simulation import persistent_fetch as driver
    original_trial = driver.floor_grasp_trial
    original_render = driver.render_scene
    moves = []

    def close_view(*args, **kwargs):
        kwargs["gif"] = True  # Caroline's existing close-up camera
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

    # Matches Caroline's verified south working stance for heldout_04.
    # Changing the scene/robot pose may require re-tuning; do not force success.
    old_forward = os.environ.get("FETCH_TEST_FORWARD_STANCE")
    old_south = os.environ.get("FETCH_TEST_SOUTH_STANCE")
    os.environ["FETCH_TEST_FORWARD_STANCE"] = "0"
    os.environ["FETCH_TEST_SOUTH_STANCE"] = "1"
    argv = ["persistent_fetch.py", "--scene", str(scene_path),
            "--plan", str(plan_path), "--output-root", str(out / "execution")]
    try:
        with (patch.object(driver,"floor_grasp_trial",filmed_trial),
              patch.object(driver,"render_scene",close_view),
              patch.object(sys,"argv",argv)):
            driver.main()
    finally:
        for key, previous in (("FETCH_TEST_FORWARD_STANCE",old_forward),
                              ("FETCH_TEST_SOUTH_STANCE",old_south)):
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

    results = list((out / "execution").glob("*/sequence_result.json"))
    if len(results) != 1:
        raise RuntimeError(f"Expected one sequence_result.json; found {len(results)}")
    result = json.loads(results[0].read_text())
    if not result.get("success") or len(moves) != 2:
        raise RuntimeError("Both Fetch relocations must succeed before creating the video")
    observations = result.get("actions_observed",[])
    if len(observations) != 2 or any("observed_scene" not in a for a in observations):
        raise RuntimeError("Observed states are required for reliable final route maps")
    return moves, [a["observed_scene"] for a in observations]


def reuse_previous_video(source, out, ffmpeg, intervals=((14,26),(32,47))):
    """Extract the two motion segments of Caroline's ORIGINAL 55-second video.

    All frames stay on disk (not loaded into memory). Alternate edits with
    different timing may require changing --motion-intervals.
    """
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    moves = []
    for i,(start,end) in enumerate(intervals,1):
        if end <= start or start < 0:
            raise ValueError("Each video interval must have end > start >= 0")
        folder=out/f"move_{i}"
        folder.mkdir()
        command=[ffmpeg,"-hide_banner","-loglevel","error","-y",
                 "-ss",str(start),"-t",str(end-start),"-i",str(source),
                 "-vf","fps=24",str(folder/"%05d.jpg")]
        subprocess.run(command,check=True)
        frames=sorted(folder.glob("*.jpg"))
        if not frames:
            raise RuntimeError(f"No frames extracted for move {i}; check intervals")
        moves.append([(frame,"reused recording") for frame in frames])
    return moves


def parse_single_interval(value):
    try:
        a, b = (float(v) for v in value.split(":"))
        if not 0 <= a < b:
            raise ValueError
        return (a,b)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected START:END, e.g. 54:60") from exc


def probe_video_duration(path, ffmpeg):
    """Read duration without downloading or loading any video frames."""
    import re
    probe = shutil.which('ffprobe')
    if probe:
        result = subprocess.run([probe,'-v','error','-show_entries',
            'format=duration','-of','default=noprint_wrappers=1:nokey=1',
            str(path)],capture_output=True,text=True)
        if result.returncode==0:
            try:
                return float(result.stdout.strip())
            except ValueError:
                pass
    result=subprocess.run([ffmpeg,'-i',str(path)],capture_output=True,text=True)
    match=re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)',
                    result.stderr)
    if not match:
        raise RuntimeError('Cannot read walker clip duration; use --walker-interval START:END')
    h,m,sec=match.groups()
    return int(h)*3600+int(m)*60+float(sec)


def extract_walker_video(source,out,ffmpeg,interval=None,seconds=6):
    """Preserve the motion from Caroline's existing walker-ending MP4.

    By default use the last six seconds, or pass --walker-interval to
    identify its exact animation if she edited a longer tail.
    """
    source=Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    duration=probe_video_duration(source,ffmpeg)
    start,end=interval if interval is not None else (max(0.,duration-seconds),duration)
    if start<0 or end>duration+.05 or end<=start:
        raise ValueError(f'Walker interval {start}:{end} not within 0:{duration:.2f}s')
    folder=out/'walker_source'
    folder.mkdir(parents=True,exist_ok=True)
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y',
                    '-ss',str(start),'-t',str(end-start),'-i',str(source),
                    '-vf','fps=24',str(folder/'%05d.jpg')],check=True)
    files=sorted(folder.glob('*.jpg'))
    if not files:
        raise RuntimeError('Could not extract walker frames; check --walker-interval')
    print(f'Preserving existing walker video: {source} ({start:.2f}-{end:.2f}s)',flush=True)
    return [(f,'walker animation (reused source)') for f in files]


def choose_walker_video(args):
    if args.walker_video is not None:
        if args.walker_video.is_file():
            return args.walker_video
        print(f"WARNING: Walker video not found: {args.walker_video}. "
              "Using illustrated A* path marker; original walker clip was not included.",flush=True)
        return None
    if args.source_video is not None and 'walker' in args.source_video.stem.lower():
        return args.source_video
    # If the ending file is present alongside Caroline's source recording,
    # find and preserve it without an extra argument.
    if args.source_video is not None:
        sibling=args.source_video.parent/'walking_access_demo_with_walker.mp4'
        if sibling.is_file():
            return sibling
    supplied=ROOT/'results/two_cube_demo/walking_access_demo_with_walker.mp4'
    return supplied if supplied.is_file() else None


def encoder_path():
    exe=shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as exc:
            raise RuntimeError("Install FFmpeg (brew install ffmpeg or pip install imageio-ffmpeg)") from exc
    encoders=subprocess.check_output([exe,"-hide_banner","-encoders"],
                                     stderr=subprocess.STDOUT,text=True)
    if "libx264" not in encoders:
        raise RuntimeError("This FFmpeg build lacks the libx264 encoder")
    return exe


def encode_video(cards, moves, out, ffmpeg, walker_frames, *,
                 walker_is_preformatted=False, crop_embedded=False, style="concise"):
    """Compose a concise 52-second story or optional older 60-second detailed cut."""
    if len(moves)!=2 or any(not m for m in moves):
        raise ValueError("Expected two nonempty recorded move sequences")
    if not walker_frames:
        raise ValueError("Expected a walker animation for the final scene")
    partial=out/"encoding.mp4"
    final=out/("walking_access_demo_concise.mp4" if style=="concise" else "walking_access_demo_with_planner.mp4")
    cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y",
         "-f","rawvideo","-pix_fmt","rgb24","-s","1280x720",
         "-r",str(FPS),"-i","-","-an","-c:v","libx264",
         "-preset","veryfast","-crf","20","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(partial)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)

    def hold(card,sec):
        data=card.convert("RGB").tobytes()
        for _ in range(round(sec*FPS)):
            process.stdin.write(data)

    def motion(frames,heading,sec,preformatted=False):
        n=round(sec*FPS)
        last_index=-1
        data=None
        for j in range(n):
            index=round(j*(len(frames)-1)/(n-1)) if n>1 else 0
            if index!=last_index:
                path,stage=frames[index]
                with Image.open(path) as photo:
                    if preformatted:
                        frame=photo.convert("RGB")
                        if frame.size!=SIZE:
                            frame=frame.resize(SIZE,Image.Resampling.LANCZOS)
                        data=frame.tobytes()
                    else:
                        data=motion_card(photo,heading,stage,crop_embedded=crop_embedded).tobytes()
                last_index=index
            process.stdin.write(data)

    # 60 s total. The final 6 s preserve an actual walker animation when
    # supplied; otherwise they show a labeled animated marker on the A* path.
    try:
        if style == "concise":
            # Course requirement: exactly two seconds of title/names,
            # brief environment explanation, simulated robot execution,
            # animated walker ending. The timeline is defined once above.
            for shot, seconds in CONCISE_TIMELINE:
                if shot == "move_1":
                    motion(moves[0], "Move 1/2  •  Fetch relocates cube", seconds)
                elif shot == "move_2":
                    motion(moves[1], "Move 2/2  •  Fetch relocates cube2", seconds)
                elif shot == "walker":
                    motion(walker_frames, "Walking route restored", seconds,
                           preformatted=walker_is_preformatted)
                else:
                    hold(cards[shot], seconds)
        elif style == "detailed":
            hold(cards["title"],2)
            hold(cards["room"],4)
            hold(cards["language"],5)
            hold(cards["grid"],6)
            hold(cards["sampling"],5)
            hold(cards["candidates"],6)
            hold(cards["methods"],3)
            motion(moves[0],"Fetch: relocate cube",9)
            hold(cards["after_1"],3)
            motion(moves[1],"Fetch: relocate cube2 and retreat",9)
            hold(cards["after_2"],2)
            motion(walker_frames,"Walking route is open",6,
                   preformatted=walker_is_preformatted)
        else:
            raise ValueError(f"Unsupported demo style: {style}")
    finally:
        process.stdin.close()
    if process.wait()!=0:
        raise RuntimeError("FFmpeg failed; check available disk space and encoder")
    partial.replace(final)
    return final


def parse_intervals(value):
    try:
        pairs=[]
        for part in value.split(","):
            a,b=part.split(":")
            pairs.append((float(a),float(b)))
        if len(pairs)!=2 or any(not 0<=a<b for a,b in pairs):
            raise ValueError
        return pairs
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected START:END,START:END e.g. 14:26,32:47") from exc



def build_final_demo(args):
    """Rebuild the final 60 s cut offline; external walker ending is opt-in."""
    from walking_access.demo.final_demo_visuals import FinalVisuals, TIMELINE, robot_frame, contact_sheet
    out = args.output_root.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    plan_path = args.plan or (args.recorded_run/'plan_used.json' if args.recorded_run else None)
    scene, goal, selected = load_inputs(args.scene.resolve(), plan_path,
                                       args.instruction, args.backend, out)
    visuals = FinalVisuals(scene, selected)
    visuals.write_validation(out)
    previews = []
    labels = []
    for shot, seconds in TIMELINE:
        if not shot.startswith('robot'):
            frame = visuals.frame(shot, seconds-.6 if shot.startswith('plan') else seconds/2)
            frame.save(out / f'final_{shot}.png')
            previews.append(frame); labels.append(shot)
    contact_sheet(previews, labels, out/'storyboard.png')
    if args.preview_only:
        print('Storyboard:', out/'storyboard.png', flush=True)
        return out
    ffmpeg = encoder_path()
    source = None
    embedded = not (args.record_execution or args.recorded_run)
    if args.record_execution:
        print('Recording fresh ManiSkill execution in:',out,flush=True)
        moves, observed = record_moves(args.scene.resolve(),out/'plan_used.json',out)
        manifest={'scene':scene,'actions':selected['actions'],
                  'moves':[[[str(p.relative_to(out)),stage] for p,stage in frames] for frames in moves],
                  'observed_scenes':observed}
        (out/'recorded_execution.json').write_text(json.dumps(manifest,indent=2))
    elif args.recorded_run:
        manifest=json.loads((args.recorded_run/'recorded_execution.json').read_text())
        if manifest['scene']!=scene or manifest['actions']!=selected['actions']:
            raise ValueError('Recorded run scene/plan does not match the requested video')
        moves=[[(args.recorded_run/p,stage) for p,stage in frames] for frames in manifest['moves']]
        if len(moves)!=2 or any(not frames for frames in moves):
            raise ValueError('Recorded run must contain two nonempty successful moves')
    else:
        source = args.source_video or ROOT/'results/two_cube_demo/walking_access_demo.mp4'
        moves = reuse_previous_video(source, out, ffmpeg, args.motion_intervals)
    external = None
    if args.walker_video:
        external = extract_walker_video(args.walker_video,out,ffmpeg,args.walker_interval)
    elif args.walker_interval:
        raise ValueError('--walker-interval requires --walker-video')
    final = ROOT/'results/two_cube_demo/walking_access_demo_final.mp4'
    partial = out/'encoding.mp4'
    cmd=[ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo',
         '-pix_fmt','rgb24','-s','1280x720','-r',str(FPS),'-i','-',
         '-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(partial)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    previews=[]; labels=[]; elapsed=0
    try:
        for shot, seconds in TIMELINE:
            print(f'{elapsed:04.1f}s: {shot}',flush=True)
            n=round(seconds*FPS)
            last_idx=-1; cached=None
            for j in range(n):
                if shot.startswith('robot') or (shot=='walker' and external):
                    frames=external if shot=='walker' else moves[int(shot[-1])-1]
                    idx=round(j*(len(frames)-1)/(n-1))
                    if idx!=last_idx:
                        with Image.open(frames[idx][0]) as photo:
                            cached=(photo.convert('RGB').resize(SIZE) if shot=='walker'
                                    else robot_frame(photo,int(shot[-1]),embedded=embedded))
                        last_idx=idx
                    frame=cached
                else:
                    frame=visuals.frame(shot,j/FPS)
                    if shot=='grid' and j<24:
                        frame=Image.blend(visuals.frame('room',5),frame,j/24)
                proc.stdin.write(frame.tobytes())
                if j==n//2:
                    previews.append(frame.copy()); labels.append(f'{elapsed+seconds/2:04.1f}s  {shot}')
            elapsed+=seconds
    finally:
        proc.stdin.close()
    if proc.wait()!=0:
        raise RuntimeError('FFmpeg failed')
    final.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(partial,final)
    contact_sheet(previews,labels,final.with_name('walking_access_demo_storyboard.jpg'))
    shutil.copyfile(out/'validation.json',final.with_name('walking_access_demo_validation.json'))
    shutil.copyfile(out/'plan_used.json',final.with_name('walking_access_demo_plan.json'))
    metadata={'source_video':str(source.resolve()) if source else None,
              'recorded_run':str(out if args.record_execution else args.recorded_run) if not embedded else None,
              'motion_intervals':args.motion_intervals if embedded else None,
              'scene':str(args.scene.resolve()),'walker_video':str(args.walker_video) if external else None,
              'walker':'external clip' if external else 'restyled animated person on planned A* path',
              'working_directory':str(out)}
    final.with_name('walking_access_demo_sources.json').write_text(json.dumps(metadata,indent=2))
    print('Final demo:',final,flush=True)
    return final


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene",type=Path,default=DEFAULT_SCENE)
    parser.add_argument("--plan",type=Path,help="Existing two-action plan.json; if omitted generate a geometric plan")
    parser.add_argument("--instruction",default=DEFAULT_INSTRUCTION)
    parser.add_argument("--backend",choices=("rules","llm"),default="rules")
    parser.add_argument("--output-root",type=Path,default=ROOT/"outputs/demo_footage")
    parser.add_argument("--preview-only",action="store_true",help="Render explanatory cards, no ManiSkill or video encoding")
    parser.add_argument("--style",choices=("final","concise","detailed"),default="final",
                        help="Polished 60s final cut (default), or legacy concise/detailed cuts")
    parser.add_argument("--source-video",type=Path,help="Reuse motion from the original 55 s MP4 instead of running ManiSkill")
    parser.add_argument("--record-execution",action="store_true",
                        help="Record fresh successful ManiSkill moves for the final cut")
    parser.add_argument("--recorded-run",type=Path,
                        help="Reuse a successful --record-execution output directory without ManiSkill")
    parser.add_argument("--motion-intervals",type=parse_intervals,default=[(14.,26.),(32.,47.)],
                        help="When reusing video: START:END,START:END (seconds)")
    parser.add_argument("--walker-video",type=Path,
                        help="Caroline's video containing her original walker animation")
    parser.add_argument("--walker-interval",type=parse_single_interval,
                        help="Walker segment START:END (seconds); defaults to last 6 seconds")
    args=parser.parse_args(argv)
    if sum(bool(v) for v in (args.record_execution,args.recorded_run,args.source_video))>1:
        parser.error('Choose only one of --record-execution, --recorded-run, --source-video')
    if (args.record_execution or args.recorded_run) and args.style!='final':
        parser.error('--record-execution and --recorded-run require --style final')

    if args.style == "final":
        return build_final_demo(args)

    scene_path=args.scene.resolve()
    if not scene_path.exists():
        parser.error(f"Scene not found: {scene_path}")
    output_root=args.output_root.resolve()
    out=output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    scene,goal,selected=load_inputs(scene_path,args.plan,args.instruction,args.backend,out)
    if args.preview_only:
        observed=None
        moves=None
    elif args.source_video:
        observed=None
        ffmpeg=encoder_path()
        moves=reuse_previous_video(args.source_video,out,ffmpeg,args.motion_intervals)
    else:
        moves,observed=record_moves(scene_path,out/"plan_used.json",out)
        ffmpeg=encoder_path()

    if args.style == "concise":
        storyboard=compact_storyboard(scene,selected,out,observed=observed)
    else:
        storyboard=create_storyboard(scene,goal,selected,out,
                                    instruction=args.instruction,backend=args.backend,
                                    observed=observed)
    print("Storyboard cards:",out,flush=True)
    walker_source=choose_walker_video(args)
    if args.preview_only:
        # Preview fallback without requiring FFmpeg or ManiSkill.
        print("Building an illustrative A* walking-path preview.",flush=True)
        if args.style == "concise":
            compact_walker_frames(storyboard["final_scene"],out,frame_count=8)
        else:
            create_walker_frames(storyboard["final_scene"],out,frame_count=8)
        print("Preview only: no simulator or video encoder was run.",flush=True)
        return out
    if walker_source is not None:
        walker_frames=extract_walker_video(walker_source,out,ffmpeg,
                                           interval=args.walker_interval)
        is_preformatted=True  # preserves Caroline's actual video ending unchanged
    else:
        if args.walker_interval is not None:
            parser.error("--walker-interval requires a walker video")
        print("Caroline's walker-ending video wasn't included; using a labeled animated A* path instead.",flush=True)
        walker_frames=(compact_walker_frames(storyboard["final_scene"],out,frame_count=16)
                       if args.style == "concise" else
                       create_walker_frames(storyboard["final_scene"],out,frame_count=16))
        is_preformatted=True
    result=encode_video(storyboard["cards"],moves,out,ffmpeg,
                        walker_frames,walker_is_preformatted=is_preformatted,
                        crop_embedded=bool(args.source_video),style=args.style)
    print("Final demo video:",result,flush=True)
    return result


if __name__=="__main__":
    main()
