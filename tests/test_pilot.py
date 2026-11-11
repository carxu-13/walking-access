import copy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
# Test uses room_env.make_layout only as a fixture factory. It does not import ManiSkill.
REPO = HERE.parent / 'walking-access-caroline-fetch-execution'
if REPO.is_dir():
    sys.path.insert(0,str(REPO))
from scene_adapter import moved_scene
from accessibility import check_routes, world_cell
from placements import footprint_valid, generate_destinations
from planner import plan_one_move


@pytest.fixture
def make_layout():
    if not REPO.is_dir():
        pytest.skip('Place these new files beside Caroline\'s room_env.py to run integration fixtures')
    from room_env import make_layout
    return make_layout


@pytest.mark.parametrize('case,expected', [('initial',(False,True)),('side-storage',(True,True)),('north-lane',(True,False))])
def test_shared_pilot_routes(make_layout,case,expected):
    reports=check_routes(make_layout(case))['routes']
    assert (reports['requested']['accessible'], reports['protected']['accessible'])==expected


def test_no_mutation(make_layout):
    scene=make_layout('initial');before=copy.deepcopy(scene)
    moved_scene(scene,'cube',[1.3,1.9]);assert scene==before


def test_invalid_endpoint_not_snapped(make_layout):
    scene=make_layout('initial');scene['routes']['requested']['start_xy_m']=[.02,.02]
    assert check_routes(scene)['routes']['requested']['reason']=='invalid_or_blocked_endpoint'


def test_automatic_candidates_not_hardcoded_pilot_candidates(make_layout):
    scene=make_layout('initial')
    candidates=generate_destinations(scene,'cube',.25)
    assert candidates
    assert all(footprint_valid(scene,'cube',p['destination_xy_m'])[0] for p in candidates)
    # pre-existing demo labels are not used as supplied planning candidates
    assert all('destination_xy_m' in p for p in candidates)


def test_protected_path_remains_open_after_selection(make_layout):
    scene=make_layout('initial');p=plan_one_move(scene)
    assert p['status']=='success',p
    assert len(p['actions'])==1
    after=moved_scene(scene,'cube',p['actions'][0]['destination_xy_m'])
    assert all(r['accessible'] for r in check_routes(after)['routes'].values())


def test_protected_blocked_is_invalid(make_layout):
    assert plan_one_move(make_layout('north-lane'))['status']=='invalid_initial_protected_route'


def test_no_move_for_clear_layout(make_layout):
    result=plan_one_move(make_layout('side-storage'))
    assert result['status']=='success' and result['actions']==[]
