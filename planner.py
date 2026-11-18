"""Zero/one-move route planning with an optional candidate feasibility callback."""
from accessibility import check_routes
from placements import generate_destinations
from scene_adapter import moved_scene


def plan_one_move(scene, spacing_m=0.25, feasibility_check=None, max_feasibility_checks=None):
    """Check candidates in cost order.

    feasibility_check(scene, action) returns a dictionary with a boolean
    'feasible' and optional 'reason'. It must leave the scene unmodified.
    The caller defines the check's scope, such as IK or collision preflight.
    Acceptance by this callback does not establish executed task success.
    """
    if max_feasibility_checks is not None and (
        type(max_feasibility_checks) is not int or max_feasibility_checks < 1
    ):
        raise ValueError('max_feasibility_checks must be a positive integer or None')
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
    diagnostics = {'route_checks': checks, 'route_clearing_candidates': len(options)}
    if not options:
        return {'status': 'no_plan_within_candidates_and_depth', 'actions': [],
                'diagnostics': diagnostics}
    options.sort(key=lambda c: (c['displacement_m'], c['object_id'], c['id']))
    if feasibility_check is not None:
        diagnostics['feasibility_checks'] = []
    for chosen in options:
        action = {'object_id': chosen['object_id'], 'destination_id': chosen['id'],
                  'destination_xy_m': list(chosen['destination_xy_m'])}
        if feasibility_check is not None:
            if (max_feasibility_checks is not None and
                    len(diagnostics['feasibility_checks']) >= max_feasibility_checks):
                return {'status': 'feasibility_budget_exhausted', 'actions': [],
                        'diagnostics': diagnostics}
            from copy import deepcopy
            result = feasibility_check(deepcopy(scene), deepcopy(action))
            if not isinstance(result, dict) or type(result.get('feasible')) is not bool:
                raise ValueError("feasibility_check must return a dictionary with boolean feasible")
            diagnostics['feasibility_checks'].append({'action': action, 'result': result})
            if not result['feasible']:
                continue
        return {'status': 'success', 'actions': [action],
                'cost': [1, chosen['displacement_m']],
                'assumption': ('synthetic_accessibility_only_execution_assumed'
                               if feasibility_check is None else 'candidate_passed_supplied_feasibility_check'),
                'diagnostics': diagnostics}
    return {'status': 'no_plan_passed_feasibility_check', 'actions': [],
            'diagnostics': diagnostics}
