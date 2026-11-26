"""Generate a close-range two-obstruction fixture using the project's actual planner."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from planner import plan
from room_env import make_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/fetch_pair'))
    args = parser.parse_args()
    scene = make_layout('initial')
    scene['scene_id'] = 'shared_stance_pair'
    first = scene['movable'][0]
    second = deepcopy(first)
    second.update(id='cube2', center_m=[2.65, .69, .02])
    scene['movable'].append(second)
    destinations = [('cube', 2.77), ('cube2', 2.67)]
    scene['placement_regions'] = [
        dict(id='storage_'+name, object_ids=[name],
             bounds_xy_m=[[x-.020001, .249999], [x+.020001, .290001]])
        for name, x in destinations
    ]
    one = plan(scene, max_moves=1)
    two = plan(scene, max_moves=2)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in [('scene', scene), ('one_move_plan', one), ('plan', two)]:
        (args.out/(name+'.json')).write_text(json.dumps(data, indent=2))
    if one['status']=='success' or two['status']!='success' or len({a['object_id'] for a in two['actions']})!=2:
        raise RuntimeError('Fixture did not require moving both objects. Inspect the saved plans.')
    print('Two distinct relocations required:', two['actions'])


if __name__=='__main__':
    main()
