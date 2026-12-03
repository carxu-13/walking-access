"""Synthetic checker integration tests; NOT measured Fetch feasibility."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest
from walking_access.simulation.room_env import make_layout
from walking_access.planning.planner import plan
from walking_access.planning.feasibility import unknown_checker
from test_checkpoint3 import two_blocker_scene


def predicted(scene, status='feasible', reason='synthetic test rule'):
    return dict(status=status, reason=reason, check_time_s=0.001,
                predicted_robot=copy.deepcopy(scene['robot']))


def test_baseline_remains_unchanged_and_checker_changes_selection():
    scene=make_layout('initial')
    base=plan(scene,max_moves=1)
    initial_dest=base['actions'][0]['destination_id']
    observed=[]
    def synthetic_checker(state, action):
        observed.append(action['destination_id'])
        if action['destination_id']==initial_dest:
            return predicted(state, 'infeasible', 'synthetic destination inaccessible')
        return predicted(state)
    aware=plan(scene,max_moves=1,feasibility_checker=synthetic_checker)
    assert base['status']=='success'
    assert aware['status']=='success', aware
    assert aware['actions'][0]['destination_id'] != initial_dest
    assert aware['diagnostics']['feasibility_checks'] > 0
    assert aware['diagnostics']['feasibility_infeasible'] > 0
    assert base['diagnostics']['feasibility_checks'] == 0


def test_unknown_checker_is_not_assumed_feasible():
    result=plan(make_layout('initial'),max_moves=1,feasibility_checker=unknown_checker)
    assert result['status']=='feasibility_unknown'
    assert result['diagnostics']['feasibility_unknown'] > 0


def test_two_move_feasibility_receives_updated_object_and_robot_state():
    scene = two_blocker_scene()
    original = copy.deepcopy(scene)
    seen=[]
    def synthetic_checker(state, action):
        seen.append((copy.deepcopy(state), copy.deepcopy(action)))
        response=predicted(state)
        response['predicted_robot']['yaw_rad']=0.42
        return response
    result=plan(scene,max_moves=2,feasibility_checker=synthetic_checker)
    assert result['status']=='success', result
    assert len(result['actions'])==2
    second_obj=result['actions'][1]['object_id']
    first_obj=result['actions'][0]['object_id']
    # Among calls, find second action corresponding to the returned plan.
    matches=[state for state,action in seen
             if action['object_id']==second_obj and
             action['destination_id']==result['actions'][1]['destination_id'] and
             any(o['id']==first_obj and o['center_m'][:2]==result['actions'][0]['destination_xy_m'] for o in state['movable'])]
    assert matches
    assert any(s['robot']['yaw_rad']==0.42 for s in matches)
    assert scene==original


def test_missing_predicted_terminal_robot_state_rejects_two_move_branch():
    scene=two_blocker_scene()
    def missing_robot(state,action):
        return dict(status='feasible',reason='synthetic only',check_time_s=0.0,predicted_robot=None)
    result=plan(scene,max_moves=2,feasibility_checker=missing_robot)
    assert result['status']=='no_plan_within_candidates_and_depth'
    assert result['diagnostics']['feasibility_unknown']>0


def test_timeout_is_unknown_and_malformed_result_fails_loudly():
    def timeout(state,action):
        raise TimeoutError('synthetic timeout')
    result=plan(make_layout('initial'),max_moves=1,feasibility_checker=timeout)
    assert result['status']=='feasibility_unknown'
    assert result['diagnostics']['feasibility_unknown']>0
    with pytest.raises(ValueError,match='status'):
        plan(make_layout('initial'),max_moves=1,feasibility_checker=lambda s,a:{'status':'maybe'})
