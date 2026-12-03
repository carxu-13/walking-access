"""Checkpoint 2: generate legal 2D geometric object-center destinations.

Does NOT inspect walking routes or claim robot grasp/transport feasibility.
"""
import math
from walking_access.planning.accessibility import object_rect, overlapping, robot_rect, room_rect
from walking_access.planning.scene_adapter import all_objects, moved_scene, validate_scene


def footprint_valid(scene, object_id, center_xy, require_robot_clear=True):
    obj = next((o for o in scene['movable'] if o['id'] == object_id), None)
    if obj is None:
        raise ValueError('Unknown movable object: ' + object_id)
    candidate = moved_scene(scene, object_id, center_xy)
    moved_obj = next(o for o in candidate['movable'] if o['id'] == object_id)
    a = object_rect(moved_obj)
    x0, y0, x1, y1 = room_rect(scene)
    if a[0] < x0-1e-9 or a[1] < y0-1e-9 or a[2] > x1+1e-9 or a[3] > y1+1e-9:
        return False, 'outside_room'
    for other in all_objects(candidate):
        if other['id'] != object_id and overlapping(a, object_rect(other)):
            return False, 'overlap:' + other['id']
    if require_robot_clear and overlapping(a, robot_rect(scene)):
        return False, 'overlap:parked_robot'
    return True, 'ok'


def generate_destinations(scene, object_id, spacing_m=0.25):
    validate_scene(scene)
    if not math.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError('spacing_m must be finite and positive')
    obj = next((o for o in scene['movable'] if o['id'] == object_id), None)
    if obj is None:
        raise ValueError('Unknown movable object: ' + object_id)
    regions = scene.get('placement_regions') or [{'id':'whole_room', 'bounds_xy_m':scene['bounds_xy_m']}]
    w, h = obj['size_m'][:2]
    candidates = {}
    for region in regions:
        if region.get('object_ids') is not None and object_id not in region['object_ids']:
            continue
        if 'bounds_xy_m' not in region:
            raise ValueError('Placement region must have bounds_xy_m')
        (x0,y0),(x1,y1) = region['bounds_xy_m']
        rx0,ry0,rx1,ry1 = room_rect(scene)
        x0,y0,x1,y1 = max(x0,rx0),max(y0,ry0),min(x1,rx1),min(y1,ry1)
        lowx,highx,lowy,highy = x0+w/2,x1-w/2,y0+h/2,y1-h/2
        if highx < lowx or highy < lowy:
            continue
        for ix in range(int(math.floor((highx-lowx+1e-9)/spacing_m))+1):
            for iy in range(int(math.floor((highy-lowy+1e-9)/spacing_m))+1):
                center = [round(lowx+ix*spacing_m,6),round(lowy+iy*spacing_m,6)]
                if math.dist(center, obj['center_m'][:2]) < 1e-8:
                    continue
                legal, _ = footprint_valid(scene, object_id, center)
                if legal:
                    key = tuple(center)
                    candidates[key] = {'id': f'{object_id}@{center[0]:.3f},{center[1]:.3f}',
                                       'object_id': object_id, 'destination_xy_m': center,
                                       'region_id': region['id'],
                                       'displacement_m': math.dist(center, obj['center_m'][:2])}
    return sorted(candidates.values(), key=lambda c: (c['displacement_m'],c['destination_xy_m'][0],c['destination_xy_m'][1]))
