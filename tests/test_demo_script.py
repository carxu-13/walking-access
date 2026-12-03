"""Lightweight tests for the revised recorder, without installing ManiSkill."""
import json
from pathlib import Path
import pytest

from walking_access.planning.language_interface import interpret_goal
from walking_access.planning.planner import plan
from walking_access.planning.accessibility import check_routes
from walking_access.planning.scene_adapter import load_scene, moved_scene
from walking_access.demo.demo_visuals import create_storyboard
from walking_access.demo.record_full_demo import load_inputs, parse_intervals, main


def sample_scene(root):
    return root / 'scenes/two_cube_stance_seed6502/heldout_04.json'


def test_plan_and_goal_match_scene(tmp_path, root):
    scene, goal, result=load_inputs(sample_scene(root),None,
        'Please clear the bedside to door route.','rules',tmp_path)
    assert goal['requested_route_id']=='bedside_to_door'
    assert goal['protected_route_ids']==['north_side_to_door']
    assert result['status']=='success'
    assert len(result['actions']) == 2
    assert (tmp_path/'plan_used.json').exists()


def test_observed_route_status_after_each_move(root):
    scene=load_scene(sample_scene(root))
    sol=plan(scene,max_moves=2)
    first=moved_scene(scene,sol['actions'][0]['object_id'],sol['actions'][0]['destination_xy_m'])
    final=moved_scene(first,sol['actions'][1]['object_id'],sol['actions'][1]['destination_xy_m'])
    r1=check_routes(first)['routes']
    r2=check_routes(final)['routes']
    assert not r1['requested']['accessible']
    assert r1['protected']['accessible']
    assert r2['requested']['accessible']
    assert r2['protected']['accessible']


def test_source_intervals():
    assert parse_intervals('14:26,32:47') == [(14.,26.),(32.,47.)]
    with pytest.raises(Exception):
        parse_intervals('3:2,5:6')
    with pytest.raises(Exception):
        parse_intervals('bad')


def test_preview_no_simulator(tmp_path,root):
    # --preview-only should neither create an MP4 nor import persistent_fetch.
    result=main(['--scene',str(sample_scene(root)),
                 '--preview-only','--style','detailed','--output-root',str(tmp_path)])
    assert (result/'card_room.png').is_file()
    assert (result/'card_grid.png').is_file()
    assert (result/'card_candidates.png').is_file()
    assert (result/'card_methods.png').is_file()
    assert (result/'card_after_2.png').is_file()
    assert not any(result.glob('*.mp4'))


@pytest.fixture
def root():
    return Path(__file__).resolve().parents[1]


def test_final_visuals_use_valid_plan_and_free_paths(root):
    import numpy as np
    from walking_access.demo.final_demo_visuals import FinalVisuals, TIMELINE
    scene = load_scene(sample_scene(root))
    visuals = FinalVisuals(scene, plan(scene, max_moves=2))
    assert [len(c) for c in visuals.candidates] == [1, 1]
    assert sum(seconds for _, seconds in TIMELINE) == 60
    for report in visuals.reports:
        for route in report['routes'].values():
            if route['path']:
                assert all(not report['grid'][tuple(cell)] for cell in route['path'])
    # Same final geometry, different walker positions (grid fade has finished).
    first = np.asarray(visuals.frame('walker', 2))
    later = np.asarray(visuals.frame('walker', 4))
    assert np.count_nonzero(first != later) > 100
    assert first.shape == (720, 1280, 3)


def test_display_fetch_blocks_grid_and_preserves_source(root):
    from walking_access.planning.accessibility import make_grid, world_cell
    from walking_access.demo.final_demo_visuals import FinalVisuals
    scene = load_scene(sample_scene(root))
    original_pose = list(scene['robot']['root_xyz_m'])
    visuals = FinalVisuals(scene, plan(scene, max_moves=2))
    assert scene['robot']['root_xyz_m'] == original_pose
    for state, report in zip(visuals.states, visuals.reports):
        assert state['robot']['root_xyz_m'][:2] == [.65, .55]
        # Free floor outside the physical base must still be blocked by its
        # walking-clearance inflation. This catches a purely decorative robot.
        cell = world_cell(state, (1.15, .55), report['grid'])
        assert report['grid'][cell]
        assert not make_grid(state, include_parked_robot=False)[cell]


def test_final_rejects_invented_destination(root):
    from walking_access.demo.final_demo_visuals import FinalVisuals
    scene = load_scene(sample_scene(root))
    selected = plan(scene, max_moves=2)
    selected['actions'][0]['destination_xy_m'] = [1., 1.]
    with pytest.raises(ValueError, match='valid placement'):
        FinalVisuals(scene, selected)


def test_final_fresh_recording_dispatch(tmp_path, root, monkeypatch):
    from walking_access.demo import record_full_demo as recorder
    def fake_record(scene_path, plan_path, out):
        assert scene_path == sample_scene(root)
        assert len(json.loads(plan_path.read_text())['actions']) == 2
        raise RuntimeError('fresh recorder reached')
    monkeypatch.setattr(recorder, 'record_moves', fake_record)
    monkeypatch.setattr(recorder, 'encoder_path', lambda: 'unused-encoder')
    with pytest.raises(RuntimeError, match='fresh recorder reached'):
        recorder.main(['--record-execution', '--scene', str(sample_scene(root)),
                       '--output-root', str(tmp_path)])


def test_raw_robot_frame_preserves_camera_edges():
    from PIL import Image, ImageDraw
    from walking_access.demo.final_demo_visuals import robot_frame
    photo = Image.new('RGB', (640, 480), 'black')
    draw = ImageDraw.Draw(photo)
    draw.rectangle((0, 200, 30, 280), fill='red')
    draw.rectangle((609, 200, 639, 280), fill='blue')
    frame = robot_frame(photo, 1, embedded=False)
    assert frame.getpixel((170, 360)) == (255, 0, 0)
    assert frame.getpixel((1110, 360)) == (0, 0, 255)
