"""Adapter for Caroline's room_env.make_layout() / outputs/walking_room/*/scene.json.

No ManiSkill imports: operate on the shared pilot scene as ordinary JSON.
"""
import copy
import json
from pathlib import Path


def load_scene(path):
    scene = json.loads(Path(path).read_text())
    validate_scene(scene)
    return scene


def validate_scene(scene):
    if scene.get('units') != 'm':
        raise ValueError('Expected scene units in meters')
    for k in ('bounds_xy_m', 'grid_m', 'walking_width_m', 'fixed', 'movable', 'robot', 'routes'):
        if k not in scene:
            raise ValueError(f'Missing required key {k}')
    (xmin, ymin), (xmax, ymax) = scene['bounds_xy_m']
    if not xmin < xmax or not ymin < ymax or scene['grid_m'] <= 0 or scene['walking_width_m'] < 0:
        raise ValueError('Invalid bounds or resolution/clearance')
    ids = [o['id'] for o in scene['fixed'] + scene['movable']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate object IDs')
    for o in scene['fixed'] + scene['movable']:
        if len(o['center_m']) != 3 or len(o['size_m']) != 3 or min(o['size_m']) <= 0:
            raise ValueError('Bad object center/size: ' + o['id'])
        if abs(o.get('yaw_rad', 0.0)) > 1e-9:
            raise NotImplementedError('Only axis-aligned objects supported')
    if 'root_xyz_m' not in scene['robot'] or 'footprint_size_m' not in scene['robot']:
        raise ValueError('Robot footprint and root pose required for this pilot')
    for label in ('requested', 'protected'):
        route = scene['routes'][label]
        if len(route['start_xy_m']) != 2 or len(route['goal_xy_m']) != 2:
            raise ValueError('Routes must have 2D start and goal')
    # We intentionally do not rely on the hardcoded candidates_xy_m in the pilot.
    return scene


def moved_scene(scene, object_id, center_xy):
    """Copy-on-write hypothetical movement. Preserve object height and all other state."""
    result = copy.deepcopy(scene)
    target = next((obj for obj in result['movable'] if obj['id'] == object_id), None)
    if target is None:
        raise ValueError(f'Unknown movable object: {object_id}')
    target['center_m'][:2] = [float(center_xy[0]), float(center_xy[1])]
    return result


def all_objects(scene):
    return scene['fixed'] + scene['movable']
