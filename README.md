To run simulation attempts that allow retries: 
` python evaluate_pilot.py --execute --retry-candidates --max-attempts 5 `
To run simulation attempts that don't allow retries:
` python evaluate_pilot.py --execute `
## Final research demo video

Generate the 60-second, 1280 × 720 MP4 without ManiSkill:

```bash
python record_full_demo.py
```

This uses `scenes/two_cube_stance_seed6502/heldout_04.json`, runs the existing
bounded geometric planner, and reuses `results/two_cube_demo/walking_access_demo.mp4`.
Requires the existing NumPy, Pillow, Matplotlib packages and FFmpeg with libx264.
The final deliverables are in `results/two_cube_demo/`:

- `walking_access_demo_final.mp4`
- `walking_access_demo_storyboard.jpg`
- `walking_access_demo_plan.json`, `walking_access_demo_validation.json`, and
  `walking_access_demo_sources.json` for provenance and route-check evidence.

Preview graphics only: `python record_full_demo.py --preview-only`. The command
prints its timestamped working directory under `outputs/demo_footage/`.
To record new robot footage, Caroline should activate her existing working
ManiSkill environment, use a machine with its renderer/assets available, and run:

```bash
python record_full_demo.py --record-execution
```

This uses the unchanged persistent Fetch controller and verified south stance,
records both relocations, requires successful execution, and builds the same final
MP4 with the new raw camera frames (without applying the old MP4 caption crop).
The command prints its run folder. Keep that entire folder: it contains
`move_1/`, `move_2/`, `plan_used.json`, `recorded_execution.json`, and
`execution/` with measured results. To re-edit without rerunning ManiSkill:

```bash
python record_full_demo.py --recorded-run outputs/demo_footage/RUN_FOLDER
```

The final output is still `results/two_cube_demo/walking_access_demo_final.mp4`
and replaces the previous final file. An additional copy stays in the run folder
as `encoding.mp4`. The explanatory maps retain the documented assumed parked
pose; fresh measured states are saved but do not automatically replace the maps.
Fresh recording has not been exercised on the video-editing laptop; it requires
Caroline's working simulator installation. Offline dispatch and raw-frame handling
are covered by the demo tests.

For repeat generation with the saved action sequence:

```bash
python record_full_demo.py --plan results/two_cube_demo/walking_access_demo_plan.json
```

Use an alternate original-format recording with `--source-video PATH` and
`--motion-intervals 14:26,32:47`. These intervals contain both complete relocations;
the final cut compresses them to 11 and 12 seconds. The source camera rectangle
is `(286,75)-(994,605)` in a 1280 × 720 frame. Alternate source layouts require
adjusting `robot_frame` in `final_demo_visuals.py`; it removes the original captions.
The source camera already cuts off part of Fetch's upper body; all available
camera pixels and the manipulation/retreat action are retained.

The default ending restyles the earlier moving-person concept in the same room
view and animates the person along the **actual final planned A\* path**. To
preserve an external walker MP4 instead, supply its complete animation interval:

```bash
python record_full_demo.py \
  --walker-video results/two_cube_demo/walking_access_demo_with_walker.mp4 \
  --walker-interval 47:56.96
```

An external ending is preserved as a complete frame, fitted to 1280 × 720 and
retimed to six seconds; no additional captions are imposed. Without an explicit
interval, the last six seconds are used. External content retains its own style
and geometry; the generator cannot validate a path burned into another video.
Use a 16:9 source to avoid distortion.

The explanatory maps are **predicted planner states**, not recovered simulation
measurements. Execution result JSON and the original recorded plan referenced
by `record_full_demo_original.py` are absent from this checkout. The regenerated
plan uses one geometrically valid sampled destination per cube, checks both routes
after each move, and leaves the planner's assumed parked Fetch footprint unchanged.
Robot footage shows the existing successful rollout. At the user's request,
all explanatory maps show an assumed bottom-left parked Fetch at (0.65, 0.55) m,
using the scene's actual 0.75 × 0.75 m footprint. This is a presentation assumption,
not a recovered measured working or retreat pose. The grid includes that footprint
and its 0.35 m walking-clearance inflation; all displayed A* paths are recomputed
with it present. The generator revalidates selected placements and requires route
statuses to match the original planner checks in every state. Both sets of checks
and the display robot pose are saved in the validation metadata. The source scene,
controller, and planning algorithms remain unchanged.
Provenance, illustration-scale, and time-compression notes are documented here
rather than shown as bottom footnotes in the video.
Cube footprints remain to scale; enlarged shaded cube symbols use leader lines
to identify those footprints during the room and planning shots. A small note
states “Users can also specify additional constraints.” followed by
“In this example: protect the dashed north path.” with a light-blue dashed
line key. The actual protected A* path uses matching light-blue dashes; the requested
path is solid teal when accessible. Rings, numbered labels, the magnified corridor
inset, and the animated person are explanatory graphics. Bed details stay within
the existing bed footprint. No new collision geometry is introduced.

Timeline: title 0–2 s; request 2–8; grid 8–15; two planned relocations 15–28;
physical move 1 28–39; intermediate check 39–42; physical move 2 and retreat
42–54; accessible route and walker 54–60. No narration or music is added.
Legacy generation remains available with `--style concise` or `--style detailed`.

Validation: `python -m pytest tests -q`. The final renderer rejects destinations
outside generated candidates, requires blocked/open → blocked/open → open/open,
and verifies every displayed A* cell is free. Storyboard and metadata are generated
with each video; inspect the MP4 after changing timing, scene, or source footage.
