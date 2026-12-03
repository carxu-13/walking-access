"""Pure-Python tests; no ManiSkill or network access required."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from walking_access.simulation.room_env import make_layout
from walking_access.planning.planner import plan
from walking_access.simulation.preflight import check_preflight
from walking_access.planning.language_interface import interpret_goal, validate_goal, ClarificationNeeded
from walking_access.planning.scene_adapter import moved_scene
from walking_access.planning.accessibility import check_routes
from walking_access.experiments import evaluate_pilot


def build_two_cube_scene():
    scene = make_layout('initial')
    second = copy.deepcopy(scene['movable'][0])
    second['id'] = 'cube2'
    second['center_m'][:2] = [2.65, .80]
    scene['movable'].append(second)
    scene['scene_id'] = 'two_cube_geometry_fixture'
    scene['layout'] = 'synthetic_two_cube_geometry_only'
    # Constrain storage REGIONS only; positions remain generated automatically.
    def region(name, xy, object_id):
        x, y = xy
        return {'id': name, 'object_ids': [object_id],
                'bounds_xy_m': [[x-.02, y-.02], [x+.02, y+.02]]}
    scene['placement_regions'] = [region('storage1', (1.3, 1.9), 'cube'),
                                  region('storage2', (1.3, 2.2), 'cube2')]
    return scene


def test_preflight_positive_is_only_screening():
    scene = make_layout('initial')
    before = copy.deepcopy(scene)
    action = plan(scene, max_moves=1)['actions'][0]
    result = check_preflight(scene, action)
    assert result['status'] == 'passed'
    assert result['duration_s'] >= 0
    assert 'arm trajectory unchecked' in result['reason']
    assert scene == before


def test_preflight_unknown_for_unsupported_two_object_executor():
    scene = build_two_cube_scene()
    result = check_preflight(scene, {'object_id':'cube', 'destination_xy_m':[1.3,1.9]})
    assert result['status'] == 'unknown'


def test_preflight_rejects_invalid_footprint():
    scene = make_layout('initial')
    result = check_preflight(scene, {'object_id':'cube','destination_xy_m':[3,1.95]})
    assert result['status'] == 'rejected'
    assert result['reason'].startswith('overlap:')


def test_two_cube_geometry_not_one_move():
    scene = build_two_cube_scene()
    assert not plan(scene,max_moves=1)['actions']
    result = plan(scene,max_moves=2)
    assert len(result['actions']) == 2
    for action in result['actions']:
        scene = moved_scene(scene, action['object_id'], action['destination_xy_m'])
        assert check_routes(scene)['routes']['protected']['accessible']
    assert check_routes(scene)['routes']['requested']['accessible']


def test_language_rules_named_route():
    scene = make_layout('initial')
    result = interpret_goal('Please clear the bedside to door route',scene)
    assert result['requested_route_id'] == 'bedside_to_door'
    assert result['protected_route_ids'] == ['north_side_to_door']


def test_language_rules_requires_clarification():
    with pytest.raises(ClarificationNeeded):
        interpret_goal('Please clear the way',make_layout('initial'))


def test_language_fails_closed_for_protected_route():
    with pytest.raises(ClarificationNeeded):
        validate_goal({'requested_route_id':'north_side_to_door'},make_layout('initial'))


def test_language_llm_stub_validated():
    result = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps({'requested_route_id':'bedside_to_door'})))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: result)))
    assert interpret_goal('clear my way',make_layout('initial'),backend='llm',client=client)['requested_route_id']=='bedside_to_door'


def test_language_llm_hallucinated_route_rejected():
    result = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps({'requested_route_id':'kitchen_to_hall'})))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: result)))
    with pytest.raises(ClarificationNeeded):
        interpret_goal('clear my way',make_layout('initial'),backend='llm',client=client)


def test_independent_final_process_is_distinct(monkeypatch, tmp_path):
    scene = make_layout('initial')
    action = {'object_id':'cube','destination_id':'mock','destination_xy_m':[1.3,1.9]}
    folders = []
    def fake_run(state, requested_action, folder, timeout, gif=False):
        folders.append(folder)
        assert requested_action == action
        return dict(action=requested_action, feasible=True, infrastructure_error=False,
                    execution_status='completed', reason='mock', result_file='',
                    placement_success=True, retreat_success=True,
                    requested_after=True, protected_after=True, wall_time_s=1.0)
    def fake_plan(state, **kwargs):
        if kwargs.get('feasibility_checker'):
            checker=kwargs['feasibility_checker']
            assert checker(state, action)['status']=='feasible'
        return {'status':'success','actions':[action], 'cost':[1,1.0],
                'diagnostics':{'planning_time_s':0.01}}
    monkeypatch.setattr(evaluate_pilot,'run_candidate',fake_run)
    monkeypatch.setattr(evaluate_pilot,'make_plan',fake_plan)
    monkeypatch.setattr(evaluate_pilot,'development_cases',lambda:[('mock_case',scene)])
    monkeypatch.setattr(evaluate_pilot,'checker_result',lambda a,t:dict(
        status='feasible', reason='synthetic test', check_time_s=t,
        predicted_robot=copy.deepcopy(scene['robot'])))
    monkeypatch.setattr(sys,'argv',['evaluate_pilot.py','--execute','--retry-candidates',
                                    '--max-moves','1','--independent-final-execution',
                                    '--output-root',str(tmp_path)])
    evaluate_pilot.main()
    root=next(tmp_path.iterdir())
    rows=json.loads((root/'summary.json').read_text())
    assert rows[0]['selection_success'] is True
    assert rows[0]['final_success'] is True
    assert len(folders)==2
    assert folders[0] != folders[1]
    assert folders[1].name=='independent_final'


def test_two_move_sequence_passes_updated_state_through_callback():
    from walking_access.simulation.sequence_execution import execute_sequence
    scene = build_two_cube_scene()
    plan_result = plan(scene,max_moves=2)
    seen=[]
    def simulated_callback(current,action):
        seen.append((copy.deepcopy(current),copy.deepcopy(action)))
        return {'success':True,'observed_scene':moved_scene(current,action['object_id'],action['destination_xy_m'])}
    result=execute_sequence(scene,plan_result,simulated_callback)
    assert result['success']
    assert len(seen)==2
    first=seen[0][1]
    moved_id=first['object_id']
    object_at_next=next(o for o in seen[1][0]['movable'] if o['id']==moved_id)
    assert object_at_next['center_m'][:2]==first['destination_xy_m']
    assert all(step['observed_routes']['protected'] for step in result['steps'])


def test_two_move_sequence_fails_closed_without_observation():
    from walking_access.simulation.sequence_execution import execute_sequence,StateContinuityUnavailable
    scene=build_two_cube_scene()
    result=plan(scene,max_moves=2)
    with pytest.raises(StateContinuityUnavailable):
        execute_sequence(scene,result,lambda *a:{'success':True})


def test_baseline_independent_final_only_one_simulation(monkeypatch,tmp_path):
    scene=make_layout('initial')
    action=plan(scene,max_moves=1)['actions'][0]
    calls=[]
    def fake_run(*args,**kwargs):
        calls.append(args[2])
        return dict(action=action,feasible=True,execution_status='completed',
                    placement_success=True,retreat_success=True,
                    requested_after=True,protected_after=True,
                    reason='synthetic test',result_file='',wall_time_s=1.0)
    monkeypatch.setattr(evaluate_pilot,'development_cases',lambda:[('baseline',scene)])
    monkeypatch.setattr(evaluate_pilot,'run_candidate',fake_run)
    monkeypatch.setattr(sys,'argv',['evaluate_pilot.py','--execute','--max-moves','1',
                                    '--independent-final-execution', '--output-root',str(tmp_path)])
    evaluate_pilot.main()
    rows=json.loads((next(tmp_path.iterdir())/'summary.json').read_text())
    assert len(calls)==1
    assert rows[0]['final_success'] is True
    assert rows[0]['selection_success']==''
