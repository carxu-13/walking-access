"""Generate a synthetic two-cube scene and verify two-move GEOMETRIC planning.

No Fetch physics execution is claimed. The current room_env.py pilot supports
only one cube and cannot restore a complete state between physical moves.
"""
import argparse
import copy
import json
from pathlib import Path
from room_env import make_layout
from planner import plan
from scene_adapter import moved_scene
from accessibility import check_routes


def build_two_cube_scene():
    scene = make_layout('initial')
    second = copy.deepcopy(scene['movable'][0])
    second['id'] = 'cube2'
    second['center_m'][:2] = [2.65, .80]
    scene['movable'].append(second)
    scene['scene_id'] = 'two_cube_geometry_fixture'
    scene['layout'] = 'synthetic_two_cube_geometry_only'
    # Constrain storage REGIONS only; positions remain generated automatically.
    def region(name, xy, object_id):
        x, y = xy
        return {'id': name, 'object_ids': [object_id],
                'bounds_xy_m': [[x-.02, y-.02], [x+.02, y+.02]]}
    scene['placement_regions'] = [region('storage1', (1.3, 1.9), 'cube'),
                                  region('storage2', (1.3, 2.2), 'cube2')]
    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('outputs/two_cube_geometry'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scene = build_two_cube_scene()
    (args.out/'scene.json').write_text(json.dumps(scene, indent=2))
    one = plan(scene, max_moves=1)
    two = plan(scene, max_moves=2)
    (args.out/'one_move_plan.json').write_text(json.dumps(one, indent=2))
    (args.out/'two_move_plan.json').write_text(json.dumps(two, indent=2))
    if two['status'] == 'success':
        state = scene
        stages = []
        for action in two['actions']:
            state = moved_scene(state, action['object_id'], action['destination_xy_m'])
            stages.append({k: r['accessible'] for k, r in check_routes(state)['routes'].items()})
        (args.out/'stage_routes.json').write_text(json.dumps(stages, indent=2))
    print('one-move:', one['status'])
    print('two-move:', two['status'])
    print('PHYSICS EXECUTION: NOT SUPPORTED; full robot and object state transfer required')


if __name__ == '__main__':
    main()
