"""Shared bounded rearrangement search with optional feasibility checking.

Caroline's room_env scene dictionary is the input. Candidate placements come from
placements.generate_destinations on EACH hypothetical state, not hardcoded poses.

A predicted successful relocation here is a geometric assumption, NOT a robot
feasibility prediction or a physical execution result.
"""
import math
import time
import copy

from walking_access.planning.feasibility import normalize_feasibility, apply_predicted_robot_state

from walking_access.planning.accessibility import check_routes
from walking_access.planning.placements import generate_destinations
from walking_access.planning.scene_adapter import moved_scene, validate_scene


def _accessible(report, names):
    return all(report[name]['accessible'] for name in names)


def _action(dest):
    return {
        'object_id': dest['object_id'],
        'destination_id': dest['id'],
        'destination_xy_m': list(dest['destination_xy_m']),
    }


def _action_key(action):
    return (action['object_id'], action['destination_id'])


def _solution(actions, displacement, checks, candidates_tested, elapsed, feasibility_counts, execution_aware):
    return {
        'status': 'success',
        'actions': actions,
        'cost': [len(actions), round(displacement, 9)],
        'assumption': ('robot_feasibility_predictions_only' if execution_aware else 'synthetic_accessibility_only_execution_assumed') if actions else 'no_move_needed',
        'diagnostics': {
            'route_checks': checks,
            'candidate_actions_checked': candidates_tested,
            'planning_time_s': round(elapsed, 6),
            'feasibility_checks': feasibility_counts['checks'],
            'feasibility_infeasible': feasibility_counts['infeasible'],
            'feasibility_unknown': feasibility_counts['unknown'],
            'feasibility_results': feasibility_counts['records'],
        },
    }


def plan(scene, max_moves=2, spacing_m=0.25, feasibility_checker=None,
         max_feasibility_checks=None, stop_on_unknown=False):
    """Find minimum-relocation route-clearing plan, up to two relocations.

    Protected routes (all routes except 'requested') must be clear initially and
    after every move. The requested route need only be clear in the FINAL state.

    If feasibility_checker is provided, call checker(state_before, action) for
    every considered move. Its output MUST be feasible/infeasible/unknown;
    only feasible is accepted. For second moves, the checker sees the predicted
    robot pose from the first move. Predictions do NOT guarantee execution.
    """
    if max_moves not in (0, 1, 2):
        raise ValueError('This starter supports max_moves=0, 1, or 2')
    if max_feasibility_checks is not None:
        if type(max_feasibility_checks) is not int or max_feasibility_checks < 1:
            raise ValueError('max_feasibility_checks must be a positive integer')
        if max_moves != 1:
            raise ValueError('Bounded simulation checks currently require max_moves=1')
    validate_scene(scene)
    if 'requested' not in scene['routes']:
        raise ValueError("Expected a route named 'requested'")
    start = time.perf_counter()
    protected = sorted(k for k in scene['routes'] if k != 'requested')
    counts = {'route_checks': 0, 'candidate_actions_checked': 0}
    fc = {'checks': 0, 'infeasible': 0, 'unknown': 0, 'records': []}
    aware = feasibility_checker is not None

    def route_report(state):
        counts['route_checks'] += 1
        return check_routes(state)['routes']

    def destinations(state):
        for obj in sorted(state['movable'], key=lambda o: o['id']):
            for candidate in generate_destinations(state, obj['id'], spacing_m):
                counts['candidate_actions_checked'] += 1
                yield candidate

    def done(actions, cost):
        return _solution(actions, cost, counts['route_checks'],
                         counts['candidate_actions_checked'], time.perf_counter()-start, fc, aware)

    def predicted_successor(before, after_object_move, action, needs_next_move=False):
        if not aware:
            return after_object_move
        fc['checks'] += 1
        try:
            raw = feasibility_checker(copy.deepcopy(before), copy.deepcopy(action))
            result = normalize_feasibility(raw)
        except TimeoutError:
            result = {'status': 'unknown', 'reason': 'Checker timed out',
                      'check_time_s': 0.0, 'predicted_robot': None}
        fc['records'].append({'action': copy.deepcopy(action), 'result': copy.deepcopy(result)})
        if result['status'] == 'infeasible':
            fc['infeasible'] += 1
            return None
        if result['status'] == 'unknown':
            fc['unknown'] += 1
            return None
        # Without a terminal robot state we cannot correctly check a second
        # action. Single-action plans may still use a feasible prediction.
        if needs_next_move and result['predicted_robot'] is None:
            fc['unknown'] += 1
            return None
        # No silent assumption about observed object motion: object relocation
        # here remains a prediction based on intended destination.
        return apply_predicted_robot_state(after_object_move, result['predicted_robot'])

    initial = route_report(scene)
    if not _accessible(initial, protected):
        return {'status': 'invalid_initial_protected_route', 'actions': [],
                'diagnostics': {**counts, 'feasibility_checks': fc['checks'], 'feasibility_infeasible': fc['infeasible'], 'feasibility_unknown': fc['unknown'], 'feasibility_results': fc['records'], 'planning_time_s': round(time.perf_counter()-start, 6)}}
    if initial['requested']['accessible']:
        return done([], 0.0)
    if max_moves == 0:
        return {'status': 'no_plan_within_candidates_and_depth', 'actions': [],
                'diagnostics': {**counts, 'feasibility_checks': fc['checks'], 'feasibility_infeasible': fc['infeasible'], 'feasibility_unknown': fc['unknown'], 'feasibility_results': fc['records'], 'planning_time_s': round(time.perf_counter()-start, 6)}}

    # Search depth one first, while collecting intermediate states for depth two.
    # A* and geometry are evaluated independently after every hypothetical move.
    first_states = []
    best_one = None
    # Global cost ordering makes the first accepted one-move result optimal
    # within the generated candidates and the checker outcomes observed.
    ordered = sorted(destinations(scene),
                     key=lambda c: (c['displacement_m'], c['object_id'], c['id']))
    for candidate in ordered:
        after = moved_scene(scene, candidate['object_id'], candidate['destination_xy_m'])
        routes = route_report(after)
        if not _accessible(routes, protected):
            continue
        action = _action(candidate)
        cost = candidate['displacement_m']
        ordering = (cost, _action_key(action))
        if routes['requested']['accessible']:
            if (max_feasibility_checks is not None and aware and
                    fc['checks'] >= max_feasibility_checks):
                result = done([], 0.)
                result.update(status='feasibility_budget_exhausted', assumption='search_incomplete')
                result.pop('cost', None)
                return result
            successor = predicted_successor(scene, after, action, needs_next_move=False)
            if stop_on_unknown and aware and fc['records'][-1]['result']['status'] == 'unknown':
                result = done([], 0.)
                result.update(status='feasibility_unknown', assumption='search_incomplete')
                result.pop('cost', None)
                return result
            if successor is None:
                continue
            if not _accessible(route_report(successor), protected + ['requested']):
                continue
            if max_moves == 1:
                return done([action], cost)
            if best_one is None or ordering < best_one[0]:
                best_one = (ordering, action, cost)
        elif max_moves == 2:
            # Requested may remain blocked. The predicted robot state MUST
            # be used for later action feasibility and parked-footprint checks.
            successor = predicted_successor(scene, after, action, needs_next_move=True)
            if successor is not None and _accessible(route_report(successor), protected):
                first_states.append((successor, action, cost))

    if best_one is not None:
        return done([best_one[1]], best_one[2])
    if max_moves == 1:
        result = done([], 0.)
        status = ('no_plan_passed_feasibility_check' if aware and fc['checks'] else
                  'no_plan_within_candidates_and_depth')
        if fc['unknown']:
            status = 'feasibility_unknown'
        result.update(status=status, assumption='no_accepted_plan')
        result.pop('cost', None)
        return result

    best_two = None
    for intermediate, first_action, first_distance in first_states:
        # Important: regenerate candidates in the UPDATED scene, since the first
        # relocation can free space or make a destination unavailable.
        for candidate in destinations(intermediate):
            after = moved_scene(intermediate, candidate['object_id'], candidate['destination_xy_m'])
            routes = route_report(after)
            if not routes['requested']['accessible'] or not _accessible(routes, protected):
                continue
            second_action = _action(candidate)
            successor = predicted_successor(intermediate, after, second_action, needs_next_move=False)
            if successor is None or not _accessible(route_report(successor), protected + ['requested']):
                continue
            cost = first_distance + candidate['displacement_m']
            key = (cost, _action_key(first_action), _action_key(second_action))
            if best_two is None or key < best_two[0]:
                best_two = (key, first_action, second_action, cost)
    if best_two is not None:
        return done([best_two[1], best_two[2]], best_two[3])
    return {'status': 'no_plan_within_candidates_and_depth', 'actions': [],
            'diagnostics': {**counts, 'feasibility_checks': fc['checks'], 'feasibility_infeasible': fc['infeasible'], 'feasibility_unknown': fc['unknown'], 'feasibility_results': fc['records'], 'planning_time_s': round(time.perf_counter()-start, 6)}}


def plan_one_move(scene, spacing_m=0.25, feasibility_check=None):
    """Compatibility wrapper; use plan() for budgets and two-move search."""
    return plan(scene, max_moves=1, spacing_m=spacing_m,
                feasibility_checker=feasibility_check)
