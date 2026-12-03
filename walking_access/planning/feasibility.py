"""A checker is callable check_action(scene_before, action).
It returns a mapping with status in feasible/infeasible/unknown, reason,
check_time_s, and predicted_robot (robot dict or None). A positive prediction
is not physical execution. The checker must not mutate the provided inputs.
"""
import copy
import math

STATUSES = {'feasible', 'infeasible', 'unknown'}


def normalize_feasibility(result):
    if not isinstance(result, dict):
        raise ValueError('Checker must return a dictionary, not a boolean')
    status = result.get('status')
    if status not in STATUSES:
        raise ValueError('Feasibility status must be feasible, infeasible, or unknown')
    reason = result.get('reason')
    if not isinstance(reason, str) or not reason:
        raise ValueError('Feasibility result requires a nonempty reason')
    duration = result.get('check_time_s')
    if not isinstance(duration, (int, float)) or isinstance(duration, bool) or not math.isfinite(duration) or duration < 0:
        raise ValueError('Feasibility result requires a nonnegative finite check_time_s')
    predicted = result.get('predicted_robot')
    if predicted is not None:
        if not isinstance(predicted, dict) or 'root_xyz_m' not in predicted or 'footprint_size_m' not in predicted:
            raise ValueError('predicted_robot needs root_xyz_m and footprint_size_m')
        if len(predicted['root_xyz_m']) != 3 or len(predicted['footprint_size_m']) != 2:
            raise ValueError('Invalid predicted_robot dimensions')
    return {'status':status, 'reason':reason, 'check_time_s':duration, 'predicted_robot':predicted}


def apply_predicted_robot_state(object_state, predicted_robot):
    scene = copy.deepcopy(object_state)
    if predicted_robot is not None:
        scene['robot'] = copy.deepcopy(predicted_robot)
    return scene


def unknown_checker(scene, action):
    """Safe placeholder, explicitly not an available motion-feasibility test."""
    return {'status':'unknown', 'reason':'Fetch checker not connected',
            'check_time_s':0.0, 'predicted_robot':None}
