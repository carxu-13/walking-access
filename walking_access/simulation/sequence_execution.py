"""State-continuous execution *orchestration* for two-move plans.

This module does NOT implement a ManiSkill controller. `execute_action` MUST
perform an action in the same persistent simulator instance and return the
actual observed robot + object state. A freshly reset near-object rollout
cannot satisfy this contract. Mock executors are for unit tests only.
"""
import copy
from walking_access.planning.accessibility import check_routes


class StateContinuityUnavailable(RuntimeError):
    pass


def execute_sequence(scene, plan, execute_action):
    """Call execute_action(observed_state, action) in order; check settled routes.

    The callback must own a persistent env, not reset between calls. Its result
    contains `success`, `observed_scene`, `failure_stage`, `reason` and optionally
    simulator diagnostic keys. A successful sequence is not a guarantee of
    physical success unless the callback really drives a persistent simulator.
    """
    if plan.get('status') != 'success':
        return {'status':'no_plan', 'success':False, 'steps':[], 'reason':plan.get('status')}
    actions = plan.get('actions')
    if not isinstance(actions, list) or len(actions)>2:
        raise ValueError('Only zero-, one-, or two-action plans supported')
    initial = check_routes(scene)['routes']
    protected = [k for k in initial if k!='requested']
    if not all(initial[name]['accessible'] for name in protected):
        return {'status':'invalid_initial_protected_route', 'success':False, 'steps':[]}
    if not actions:
        good = all(r['accessible'] for r in initial.values())
        return {'status':'success' if good else 'no_action_blocked_route',
                'success':good, 'steps':[], 'observed_scene':copy.deepcopy(scene)}
    observed=copy.deepcopy(scene)
    steps=[]
    for i,action in enumerate(actions):
        report=execute_action(copy.deepcopy(observed),copy.deepcopy(action))
        if not isinstance(report,dict) or not isinstance(report.get('success'),bool):
            raise StateContinuityUnavailable('Executor must report success or failure')
        if not report['success']:
            return {'status':'execution_failed', 'success':False, 'steps':steps,
                    'failed_step':i+1, 'failure_stage':report.get('failure_stage','unknown'),
                    'reason':report.get('reason','unknown')}
        after=report.get('observed_scene')
        if not isinstance(after,dict) or not isinstance(after.get('robot'),dict):
            raise StateContinuityUnavailable('Missing full observed robot/scene state after action')
        if not isinstance(after.get('movable'),list):
            raise StateContinuityUnavailable('Missing observed movable-object poses')
        # Check that execution did not invent/remove objects; no silent pose resets.
        before_ids={o['id'] for o in observed['movable']}
        after_ids={o['id'] for o in after['movable']}
        if before_ids!=after_ids:
            raise StateContinuityUnavailable('Observed movable-object set changed')
        observed=copy.deepcopy(after)
        routes=check_routes(observed)['routes']
        status={name:entry['accessible'] for name,entry in routes.items()}
        steps.append({'action':copy.deepcopy(action), 'observed_routes':status})
        if not all(status[name] for name in protected):
            return {'status':'protected_route_violation', 'success':False,
                    'failed_step':i+1, 'steps':steps, 'observed_scene':observed}
    if not all(entry['accessible'] for entry in check_routes(observed)['routes'].values()):
        return {'status':'requested_route_still_blocked', 'success':False,
                'steps':steps,'observed_scene':observed}
    return {'status':'success','success':True,'steps':steps,'observed_scene':observed}


def maniskill_execute_action_not_yet_connected(scene, action):
    """Explicit guard until Caroline provides a persistent environment adapter."""
    raise StateContinuityUnavailable(
        'Current room_env.py resets Fetch near the cube per action; a persistent '
        'simulation controller and full observed state export are required')
