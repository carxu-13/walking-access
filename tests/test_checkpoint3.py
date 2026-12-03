"""Checkpoint 3 tests; run from the repository root with pytest."""
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from walking_access.planning.accessibility import check_routes
from walking_access.planning.planner import plan, plan_one_move
from walking_access.planning.placements import generate_destinations
from walking_access.planning.scene_adapter import moved_scene

try:
    from walking_access.simulation.room_env import make_layout
except ImportError as exc:
    raise RuntimeError('Run these tests from the walking-access repository root') from exc


def placement_region(name, center, object_ids=None, size=0.04):
    x, y = center
    out = {'id': name, 'bounds_xy_m': [[x-size/2, y-size/2], [x+size/2, y+size/2]]}
    if object_ids is not None:
        out['object_ids'] = object_ids
    return out


def two_blocker_scene():
    scene = make_layout('initial')
    # A second cube independently obstructs the same necessary passage.
    cube2 = copy.deepcopy(scene['movable'][0])
    cube2['id'] = 'cube2'
    cube2['center_m'][:2] = [2.65, 0.80]
    scene['movable'].append(cube2)
    scene['layout'] = 'synthetic_two_blockers'
    # Test-only small placement regions: there are no manually supplied action
    # destination lists. Placement sampling operates within these regions.
    scene['placement_regions'] = [
        placement_region('storage1', [1.30, 1.90], ['cube']),
        placement_region('storage2', [1.30, 2.20], ['cube2']),
        placement_region('bad_north', [2.65, 3.40], ['cube']),
    ]
    return scene


def test_two_moves_required_and_intermediate_requested_blocked():
    scene = two_blocker_scene()
    baseline = copy.deepcopy(scene)
    assert not check_routes(scene)['routes']['requested']['accessible']
    assert check_routes(scene)['routes']['protected']['accessible']
    assert plan(scene, max_moves=1)['status'] == 'no_plan_within_candidates_and_depth'
    outcome = plan(scene, max_moves=2)
    assert outcome['status'] == 'success', outcome
    assert len(outcome['actions']) == 2
    assert {a['object_id'] for a in outcome['actions']} == {'cube', 'cube2'}
    intermediate = moved_scene(scene, outcome['actions'][0]['object_id'], outcome['actions'][0]['destination_xy_m'])
    intermediate_routes = check_routes(intermediate)['routes']
    assert intermediate_routes['protected']['accessible']
    assert not intermediate_routes['requested']['accessible']
    final = moved_scene(intermediate, outcome['actions'][1]['object_id'], outcome['actions'][1]['destination_xy_m'])
    assert all(r['accessible'] for r in check_routes(final)['routes'].values())
    assert baseline == scene  # search must never mutate the input


def test_protected_routes_rejected_at_intermediate_states():
    scene = two_blocker_scene()
    # Using the north lane for cube would block the protected route.
    north = next(c for c in generate_destinations(scene, 'cube') if c['region_id'] == 'bad_north')
    intermediate = moved_scene(scene, 'cube', north['destination_xy_m'])
    assert not check_routes(intermediate)['routes']['protected']['accessible']
    solution = plan(scene, max_moves=2)
    assert solution['status'] == 'success'
    assert all(a['destination_id'] != north['id'] for a in solution['actions'])


def test_zero_one_and_invalid_initial_states():
    assert plan(make_layout('side-storage'), max_moves=2)['actions'] == []
    assert len(plan_one_move(make_layout('initial'))['actions']) == 1
    assert plan(make_layout('north-lane'))['status'] == 'invalid_initial_protected_route'


def test_max_moves_and_diagnostics():
    scene = two_blocker_scene()
    with pytest.raises(ValueError):
        plan(scene, max_moves=3)
    result = plan(scene, max_moves=0)
    assert result['status'] == 'no_plan_within_candidates_and_depth'
    result = plan(scene, max_moves=2)
    assert result['assumption'] == 'synthetic_accessibility_only_execution_assumed'
    assert result['diagnostics']['route_checks'] > 0
    assert result['diagnostics']['candidate_actions_checked'] > 0
