"""Synthetic geometry-only zero/one-move test. NOT a Fetch feasibility checker."""
from accessibility import check_routes
from placements import generate_destinations
from scene_adapter import moved_scene


def plan_one_move(scene, spacing_m=0.25):
    initial = check_routes(scene)['routes']
    if not initial['protected']['accessible']:
        return {'status': 'invalid_initial_protected_route', 'actions': []}
    if initial['requested']['accessible']:
        return {'status': 'success', 'actions': [], 'assumption': 'no_move_needed'}
    checks = 0
    options = []
    for obj in sorted(scene['movable'], key=lambda o: o['id']):
        for dest in generate_destinations(scene, obj['id'], spacing_m):
            checks += 1
            after = moved_scene(scene, obj['id'], dest['destination_xy_m'])
            routes = check_routes(after)['routes']
            if routes['requested']['accessible'] and routes['protected']['accessible']:
                options.append(dest)
    if not options:
        return {'status':'no_plan_within_candidates_and_depth','actions':[],
                'diagnostics':{'route_checks':checks}}
    chosen = min(options, key=lambda c: (c['displacement_m'],c['object_id'],c['id']))
    return {'status':'success', 'actions':[{'object_id':chosen['object_id'],
                'destination_id':chosen['id'], 'destination_xy_m':chosen['destination_xy_m']}],
            'cost':[1,chosen['displacement_m']],
            'assumption':'synthetic_accessibility_only_execution_assumed',
            'diagnostics':{'route_checks':checks}}
