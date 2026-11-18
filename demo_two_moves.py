"""Create a synthetic two-blocker scene from Caroline's pilot, no ManiSkill required."""
import copy
import json
from pathlib import Path
from room_env import make_layout


def placement_region(name, center, obj_id, size=0.04):
    x, y = center
    return {'id': name, 'object_ids': [obj_id],
            'bounds_xy_m': [[x-size/2,y-size/2],[x+size/2,y+size/2]]}


def main():
    scene = make_layout('initial')
    second = copy.deepcopy(scene['movable'][0])
    second['id'] = 'cube2'
    second['center_m'][:2] = [2.65, 0.80]
    scene['movable'].append(second)
    scene['layout'] = 'synthetic_two_blockers'
    scene['placement_regions'] = [
        placement_region('storage1', [1.30, 1.90], 'cube'),
        placement_region('storage2', [1.30, 2.20], 'cube2'),
        placement_region('bad_north', [2.65, 3.40], 'cube'),
    ]
    target = Path('outputs/planner_two_moves/scene.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(scene, indent=2))
    print(f'Synthetic test fixture saved: {target}')
    print('Now run: python demo_planner.py --scene outputs/planner_two_moves/scene.json --out outputs/planner_two_moves --max-moves 2')


if __name__ == '__main__':
    main()
