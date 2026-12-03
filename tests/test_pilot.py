import copy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
# Test uses room_env.make_layout only as a fixture factory. It does not import ManiSkill.
REPO = HERE
if REPO.is_dir():
    sys.path.insert(0,str(REPO))
from walking_access.simulation.room_env import make_layout
from walking_access.planning.scene_adapter import moved_scene
from walking_access.planning.accessibility import check_routes
from walking_access.planning.placements import footprint_valid, generate_destinations
from walking_access.planning.planner import plan_one_move


@pytest.mark.parametrize('case,expected', [
    ('initial', (False, True)), ('side-storage', (True, True)),
    ('north-lane', (True, False)),
])
def test_shared_pilot_routes(case, expected):
    reports = check_routes(make_layout(case))['routes']
    assert (reports['requested']['accessible'], reports['protected']['accessible']) == expected


def test_no_mutation():
    scene = make_layout('initial')
    before = copy.deepcopy(scene)
    moved_scene(scene, 'cube', [1.3, 1.9])
    assert scene == before


def test_invalid_endpoint_not_snapped():
    scene = make_layout('initial')
    scene['routes']['requested']['start_xy_m'] = [.02, .02]
    assert check_routes(scene)['routes']['requested']['reason'] == 'invalid_or_blocked_endpoint'


def test_automatic_candidates_not_hardcoded_pilot_candidates():
    scene = make_layout('initial')
    candidates = generate_destinations(scene, 'cube', .25)
    assert candidates
    assert all(footprint_valid(scene, 'cube', p['destination_xy_m'])[0] for p in candidates)


def test_protected_path_remains_open_after_selection():
    scene = make_layout('initial')
    plan = plan_one_move(scene)
    assert plan['status'] == 'success', plan
    assert len(plan['actions']) == 1
    after = moved_scene(scene, 'cube', plan['actions'][0]['destination_xy_m'])
    assert all(r['accessible'] for r in check_routes(after)['routes'].values())


def test_protected_blocked_is_invalid():
    assert plan_one_move(make_layout('north-lane'))['status'] == 'invalid_initial_protected_route'


def test_no_move_for_clear_layout():
    result = plan_one_move(make_layout('side-storage'))
    assert result['status'] == 'success' and result['actions'] == []


def test_rejected_candidate_tries_next_without_mutating_scene():
    scene = make_layout('initial')
    before = copy.deepcopy(scene)
    original = plan_one_move(scene)['actions'][0]
    calls = []
    def check(candidate_scene, action):
        calls.append(copy.deepcopy(action))
        candidate_scene['movable'].clear()
        action['object_id'] = 'mutated callback copy'
        return {'status': 'feasible' if len(calls) > 1 else 'infeasible',
                'reason': 'synthetic test callback', 'check_time_s': 0.0,
                'predicted_robot': copy.deepcopy(scene['robot'])}
    result = plan_one_move(scene, feasibility_check=check)
    assert calls[0] == original
    assert len(calls) == 2
    assert result['actions'] == [calls[1]]
    assert scene == before


def test_all_candidates_rejected():
    result = plan_one_move(make_layout('initial'),
                           feasibility_check=lambda scene, action: {
                               'status': 'infeasible', 'reason': 'synthetic rejection',
                               'check_time_s': 0.0, 'predicted_robot': None})
    assert result['status'] == 'no_plan_passed_feasibility_check'
    assert result['actions'] == []
    assert result['diagnostics']['feasibility_checks']
