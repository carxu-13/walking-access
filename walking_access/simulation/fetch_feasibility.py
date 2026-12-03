"""Convert one nearby-base simulator trial to the shared feasibility contract.

This is rollout-backed search with resets, not navigation from the input pose.
Use only for one-move evaluation. Full articulation state is not transferred.
"""
import copy
import json
import math
from pathlib import Path
from walking_access.planning.feasibility import normalize_feasibility

SCOPE = 'single_move_simulation_from_initialized_nearby_base'
GRASP = 'top_down_v1'
APPROACH = 'nearby_stance_v1'


def supported_action(scene, action):
    if action.get('grasp_id', GRASP) != GRASP or action.get('approach_id', APPROACH) != APPROACH:
        return False, 'Unsupported grasp_id or approach_id'
    objects = scene.get('movable', [])
    if len(objects) != 1 or objects[0].get('id') != 'cube' or action.get('object_id') != 'cube':
        return False, 'Current Fetch executor supports one movable object named cube'
    return True, ''


def checker_result(attempt, duration):
    """Fail closed on missing evidence or unclassified exceptions."""
    result = dict(status='unknown', reason=attempt.get('reason') or 'Unclassified execution result',
                  check_time_s=duration, predicted_robot=None)
    if attempt.get('infrastructure_error'):
        return normalize_feasibility(result)
    if attempt.get('feasible') is True:
        try:
            measured = json.loads(Path(attempt['result_file']).with_name('measured_scene.json').read_text())
            robot = copy.deepcopy(measured['robot'])
            for key, length in [('root_xyz_m', 3), ('footprint_size_m', 2)]:
                values = robot[key]
                if len(values) != length or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in values
                ):
                    raise ValueError('Invalid measured robot dimensions or coordinates')
            if min(robot['footprint_size_m']) <= 0:
                raise ValueError('Invalid measured footprint')
            result.update(status='feasible', predicted_robot=robot,
                          reason='Rollout passed placement, retreat, and measured routes; nearby-base scope')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result['reason'] = f'Missing or invalid measured terminal robot state: {exc}'
        return normalize_feasibility(result)
    # These indicate failure of this particular stance/trajectory policy.
    # Other exceptions (including programmer errors) remain UNKNOWN.
    known = ('No nearby stance passed', 'Working stance overlaps', 'Placement IK failed',
             'IK failed', 'Tracking stalled with furniture contact', 'TCP tracking error',
             'Tracking correction exceeded bounds', 'floor contact',
             'Finger mesh came within', 'Lost grasp during', 'Cube slipped',
             'Could not verify two-finger grasp', 'Could not verify sustained',
             'Release failed', 'Placement verification failed', 'Base drift exceeded',
             'Retreat contact between', 'Base retreat stalled', 'Cube displaced',
             'Straight retreat sweep intersects', 'No route-clearing position found',
             'Base moved more than', 'Torso did not reach',
             'Execution did not satisfy all success checks','Commanded path rejected before transport:',)
    if any(message in result['reason'] for message in known):
        result['status'] = 'infeasible'
    return normalize_feasibility(result)
