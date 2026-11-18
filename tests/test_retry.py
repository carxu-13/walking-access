"""Retry orchestration tests without ManiSkill; subprocess results are simulated."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def modules(monkeypatch):
    def stub(name, **items):
        m=ModuleType(name)
        m.__dict__.update(items)
        monkeypatch.setitem(sys.modules,name,m)
    def check(scene):
        return {'routes': {'requested': {'accessible': 'destination' in scene},
                           'protected': {'accessible': True}}}
    candidates=[{'id':str(i), 'object_id':'cube', 'destination_xy_m':[i,0],
                 'displacement_m':i} for i in (1,2,3)]
    stub('accessibility',check_routes=check)
    stub('placements',generate_destinations=lambda *a:list(reversed(candidates)))
    stub('scene_adapter',moved_scene=lambda scene,obj,xy:dict(scene,destination=xy))
    stub('room_env',make_layout=lambda _: {'movable':[{'id':'cube','center_m':[0,0,0]}]})
    def load(name):
        spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
        module=importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules,name,module)
        spec.loader.exec_module(module)
        return module
    return load('planner'),load('evaluate_pilot')

def test_reject_retry_accept_and_no_mutation(modules):
    planner,_=modules
    scene={'movable':[{'id':'cube'}]}
    seen=[]
    def callback(s,a):
        seen.append(a['destination_id'])
        s['movable'].clear()
        return {'feasible':len(seen)==2}
    result=planner.plan_one_move(scene,feasibility_check=callback,max_feasibility_checks=3)
    assert seen==['1','2']
    assert result['actions'][0]['destination_id']=='2'
    assert scene['movable']==[{'id':'cube'}]

def test_budget_differs_from_exhausted_candidates(modules):
    p,_=modules
    scene={'movable':[{'id':'cube'}]}
    callback=lambda *a:{'feasible':False}
    assert p.plan_one_move(scene,feasibility_check=callback,max_feasibility_checks=1)['status']=='feasibility_budget_exhausted'
    assert p.plan_one_move(scene,feasibility_check=callback,max_feasibility_checks=3)['status']=='no_plan_passed_feasibility_check'

def test_baseline_and_no_move(modules):
    p,_=modules
    scene={'movable':[{'id':'cube'}]}
    assert p.plan_one_move(scene)['actions'][0]['destination_id']=='1'
    def never(*args): raise AssertionError('should not execute')
    assert p.plan_one_move(dict(scene,destination=[1,0]),feasibility_check=never)['actions']==[]

@pytest.mark.parametrize('failure',[None,'route','placement','retreat','returncode','missing','timeout'])
def test_execution_requires_all_evidence(modules,monkeypatch,tmp_path,failure):
    _,ev=modules
    def run(command,**kw):
        if failure=='timeout': raise subprocess.TimeoutExpired(command,1)
        if failure=='missing':
            kw['stdout'].write('ImportError: missing dependency\n')
            return SimpleNamespace(returncode=1)
        output=Path(command[command.index('--output-root')+1])/'floor-relocation'/'run'
        output.mkdir(parents=True)
        result={'success':True,'placement_success':failure!='placement',
                'base_retreat':{'passed':failure!='retreat'},
                'routes_after':{'requested':{'accessible':failure!='route'},
                                'protected':{'accessible':True}}}
        (output/'relocation_result.json').write_text(json.dumps(result))
        return SimpleNamespace(returncode=1 if failure=='returncode' else 0)
    monkeypatch.setattr(ev.subprocess,'run',run)
    action={'object_id':'cube','destination_id':'1','destination_xy_m':[1,0]}
    result=ev.run_candidate({},action,tmp_path/'attempt',1)
    assert result['feasible']==(failure is None)
    assert (tmp_path/'attempt'/'attempt.json').exists()
    if failure in ('timeout','missing'): assert result['infrastructure_error']
