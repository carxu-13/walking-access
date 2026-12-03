"""Contract/search tests: no ManiSkill dependency or claims of physics validation."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
import pytest
ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def modules(monkeypatch):
    def load(name):
        spec=importlib.util.spec_from_file_location(name, ROOT.joinpath(*name.split('.')).with_suffix('.py'))
        module=importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules,name,module)
        spec.loader.exec_module(module)
        return module
    def stub(name,**attrs):
        m=ModuleType(name);m.__dict__.update(attrs);monkeypatch.setitem(sys.modules,name,m)
    def routes(s):
        return {'routes':{'requested':{'accessible':s.get('moved',False) and not s.get('robot',{}).get('blocks',False)},
                          'protected':{'accessible':True}}}
    stub('walking_access.planning.accessibility',check_routes=routes)
    stub('walking_access.planning.scene_adapter',validate_scene=lambda x:None,
         moved_scene=lambda s,o,xy:dict(s,moved=True))
    stub('walking_access.planning.placements',generate_destinations=lambda *args:[
        {'id':str(i),'object_id':'cube','destination_xy_m':[i,0],'displacement_m':i} for i in [3,1,2]])
    stub('walking_access.simulation.room_env',make_layout=lambda case:{'movable':[{'id':'cube','center_m':[0,0,0]}]})
    load('walking_access.planning.feasibility')
    adapter=load('walking_access.simulation.fetch_feasibility');p=load('walking_access.planning.planner');ev=load('walking_access.experiments.evaluate_pilot')
    return p,adapter,ev

SCENE={'movable':[{'id':'cube'}], 'routes':{'requested':{},'protected':{}},'robot':{}}
def answer(status='feasible',robot=None):
    return dict(status=status,reason='test',check_time_s=.1,predicted_robot=robot)

def test_cost_order_and_retry(modules):
    p,_,_=modules;seen=[]
    def check(s,a):
        seen.append(a['destination_id']);s['movable'].clear()
        return answer('infeasible' if len(seen)==1 else 'feasible')
    result=p.plan(SCENE,max_moves=1,feasibility_checker=check,max_feasibility_checks=5)
    assert seen==['1','2'] and result['actions'][0]['destination_id']=='2'
    assert SCENE['movable']==[{'id':'cube'}]
    assert len(result['diagnostics']['feasibility_results'])==2

def test_budget(modules):
    p,_,_=modules
    r=p.plan(SCENE,max_moves=1,feasibility_checker=lambda *a:answer('infeasible'),max_feasibility_checks=1)
    assert r['status']=='feasibility_budget_exhausted'
    assert r['diagnostics']['feasibility_checks']==1

def test_unknown_stops(modules):
    p,_,_=modules
    r=p.plan(SCENE,max_moves=1,feasibility_checker=lambda *a:answer('unknown'),stop_on_unknown=True)
    assert r['status']=='feasibility_unknown' and r['diagnostics']['feasibility_checks']==1

def test_terminal_robot_used(modules):
    p,_,_=modules
    robot={'root_xyz_m':[0,0,0],'footprint_size_m':[.75,.75],'blocks':True}
    r=p.plan(SCENE,max_moves=1,feasibility_checker=lambda *a:answer(robot=robot))
    assert not r['actions']

def test_wrapper_forwards(modules):
    p,_,_=modules
    assert p.plan_one_move(SCENE,feasibility_check=lambda *a:answer('infeasible'))['actions']==[]

def test_two_move_geometry_still_works(modules,monkeypatch):
    p,_,_=modules
    monkeypatch.setattr(p,'moved_scene',lambda s,o,xy:dict(s,depth=s.get('depth',0)+1))
    monkeypatch.setattr(p,'check_routes',lambda s:{'routes':{
        'requested':{'accessible':s.get('depth',0)>=2},'protected':{'accessible':True}}})
    assert not p.plan(SCENE,max_moves=1)['actions']
    assert len(p.plan(SCENE,max_moves=2)['actions'])==2

@pytest.mark.parametrize('reason,status',[
    ('Tracking stalled with furniture contact','infeasible'),
    ('NameError: missing_name','unknown'),('Execution timed out','unknown')])
def test_classification(modules,reason,status):
    _,a,_=modules
    assert a.checker_result({'feasible':False,'reason':reason},.2)['status']==status

def test_measured_robot_required(modules,tmp_path):
    _,a,_=modules
    attempt={'feasible':True,'result_file':str(tmp_path/'relocation_result.json')}
    assert a.checker_result(attempt,.2)['status']=='unknown'
    robot={'root_xyz_m':[.8,.4,0],'footprint_size_m':[.75,.75]}
    (tmp_path/'measured_scene.json').write_text(json.dumps({'robot':robot}))
    assert a.checker_result(attempt,.2)['predicted_robot']==robot

def test_unsupported_ids(modules):
    _,a,_=modules
    assert not a.supported_action(SCENE,{'object_id':'cube','grasp_id':'sideways'})[0]

def test_cli_rejects_two_move_execution(modules,monkeypatch):
    _,_,ev=modules
    monkeypatch.setattr(sys,'argv',['evaluate_pilot.py','--execute','--max-moves','2'])
    with pytest.raises(SystemExit) as e: ev.main()
    assert e.value.code==2

def test_evaluator_retry_end_to_end(modules,monkeypatch,tmp_path):
    _,_,ev=modules
    monkeypatch.setattr(ev,'development_cases',lambda:[('test_case',dict(SCENE))])
    seen=[]
    def run(scene,action,folder,timeout,gif):
        seen.append(action['destination_id'])
        folder.mkdir(parents=True)
        robot={'root_xyz_m':[.8,.4,0],'footprint_size_m':[.75,.75]}
        (folder/'measured_scene.json').write_text(json.dumps({'robot':robot}))
        success=len(seen)==2
        return dict(action=action,feasible=success,execution_status='completed' if success else 'failed',
                    reason='ok' if success else 'Tracking stalled with furniture contact',
                    result_file=str(folder/'relocation_result.json'),placement_success=success,
                    retreat_success=success,requested_after=success,protected_after=True)
    monkeypatch.setattr(ev,'run_candidate',run)
    monkeypatch.setattr(sys,'argv',['evaluate_pilot.py','--execute','--max-moves','1',
                                   '--retry-candidates','--output-root',str(tmp_path)])
    ev.main()
    summary=json.loads(next(tmp_path.glob('*/summary.json')).read_text())[0]
    assert seen==['1','2']
    assert summary['overall_success'] and summary['attempt_count']==2
    assert summary['checker_status']=='feasible' and summary['predicted_requested']
