"""Geometry regression with packaged Fetch assets; no renderer or simulation reset."""
import os
from pathlib import Path

from articulated_fetch import JOINTS, matrix, screen
from room_env import make_layout


def test_clear_and_wall_blocked_transport():
    if os.environ.get('FETCH_URDF'):
        urdf = Path(os.environ['FETCH_URDF'])
    else:
        from mani_skill.agents.robots.fetch.fetch import Fetch
        urdf = Path(Fetch.urdf_path)
    scene = make_layout('initial')
    q = dict(zip(JOINTS, [0,0,0,.386,0,-.370,.562,-1.032,.695,.955,-.1,2.077,0,.015,.015], strict=True))
    base = matrix([2.21,.41,0])
    cube = matrix(scene['movable'][0]['center_m'])
    action = dict(object_id='cube', destination_xy_m=[2.77,.27])
    def check():
        return screen(scene,action,urdf,q,base,cube,retreat=False)
    clear = check()
    assert clear['status']=='passed', clear['reason']
    scene['fixed'].append(dict(id='post',center_m=[2.77,.27,.13],size_m=[.06,.06,.20]))
    blocked = check()
    assert blocked['status']=='rejected' and 'post' in blocked['reason'], blocked
