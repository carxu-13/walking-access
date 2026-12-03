"""Run Angelica's sequence driver with two dynamic cubes and one live Fetch."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import math
from datetime import datetime

import numpy as np
from walking_access.simulation.fetch_executor import array, transform
from walking_access.simulation.room_env import configure_working_stance, floor_grasp_trial, render_scene
from walking_access.planning.scene_adapter import validate_scene
from walking_access.planning.placements import footprint_valid
from walking_access.simulation.sequence_execution import execute_sequence


def observed(env, template):
    task=env.unwrapped
    state=deepcopy(template)
    for obj in state['movable']:
        actor=task.objects[obj['id']]
        t=transform(actor.pose)
        obj['center_m']=t[:3,3].tolist()
        obj['size_m']=(abs(t[:3,:3])@obj['size_m']).tolist()
        obj['observed_pose']=array(actor.pose.raw_pose).reshape(-1).tolist()
        obj['linear_velocity_m_s']=array(actor.get_linear_velocity()).reshape(-1).tolist()
        obj['angular_velocity_rad_s']=array(actor.get_angular_velocity()).reshape(-1).tolist()
    agent=task.agent
    base=transform(agent.base_link.pose)
    robot=state['robot']
    robot.update(root_xyz_m=base[:3,3].tolist(), yaw_rad=0,
                 measured_yaw_rad=math.atan2(base[1,0],base[0,0]),
                 footprint_size_m=(abs(base[:2,:2])@robot['footprint_size_m']).tolist(),
                 joint_names=[j.name for j in agent.robot.get_active_joints()],
                 qpos=array(agent.robot.get_qpos()).reshape(-1).tolist(),
                 qvel=array(agent.robot.get_qvel()).reshape(-1).tolist())
    return state


def run_live(env, layout, plan, output):
    from walking_access.simulation.articulated_fetch import live_arm_guard, screen
    task=env.unwrapped
    records=[]
    def action_callback(before, action):
        index=len(records)+1
        folder=output/f'action_{index:02d}'
        folder.mkdir()
        name=action['object_id']
        item=dict(action=action,index=index)
        records.append(item)
        final=index==len(plan['actions'])
        try:
            valid,reason=footprint_valid(before,name,action['destination_xy_m'])
            if not valid:
                raise ValueError(reason)
            # Existing primitive uses movable[0] for the active object's geometry.
            local=deepcopy(before)
            local['movable'].sort(key=lambda o:o['id']!=name)
            poses={o['id']:transform(task.objects[o['id']].pose) for o in layout['movable']}
            nominal=deepcopy(local)
            for obj in nominal['movable']:
                obj['size_m']=next(o['size_m'] for o in layout['movable'] if o['id']==obj['id'])
            robot=before['robot']
            item['failure_stage']='articulated preflight'
            pre=screen(nominal,action,task.agent.urdf_path,
                       dict(zip(robot['joint_names'],robot['qpos'],strict=True)),
                       transform(task.agent.robot.pose),poses[name],final,poses)
            (folder/'articulated_preflight.json').write_text(json.dumps(pre,indent=2))
            if pre['status']!='passed':
                raise RuntimeError(f"{pre['status']}: {pre['reason']}")
            item['failure_stage']='physical execution'
            floor_grasp_trial(env,folder,local,action['destination_xy_m'],
                              base_retreat=final,active_id=name, intermediate=not final,
                              command_guard=live_arm_guard(task, nominal, action))
            result=json.loads((folder/'relocation_result.json').read_text())
            if not result['success']:
                raise RuntimeError(result.get('error','Placement or route checks failed'))
            after=observed(env,layout)
            # Verify previous placements still hold after subsequent manipulation.
            latest={a['object_id']:a['destination_xy_m'] for a in plan['actions'][:index]}
            for obj in after['movable']:
                if obj['id'] in latest and np.linalg.norm(np.array(obj['center_m'][:2])-latest[obj['id']])>.02:
                    raise RuntimeError(f"Previously placed object displaced: {obj['id']}")
                if np.linalg.norm(obj['linear_velocity_m_s'])>.03 or np.linalg.norm(obj['angular_velocity_rad_s'])>.2:
                    raise RuntimeError(f"Object still moving: {obj['id']}")
            (folder/'measured_scene.json').write_text(json.dumps(after,indent=2))
            item.pop('failure_stage')
            item.update(success=True,observed_scene=after)
        except Exception as exc:
            item.update(success=False,reason=str(exc),observed_scene=observed(env,layout))
        (folder/'action_result.json').write_text(json.dumps(item,indent=2))
        return item
    result=execute_sequence(observed(env,layout),plan,action_callback)
    result['actions_observed']=records
    result['final_scene']=observed(env,layout)
    (output/'sequence_result.json').write_text(json.dumps(result,indent=2))
    print(result['status'],output/'sequence_result.json',flush=True)
    if not result['success']:
        raise RuntimeError(result.get('reason',result['status']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output-root',type=Path,default=Path('outputs/persistent_fetch'))
    a=p.parse_args()
    scene=json.loads(a.scene.read_text())
    validate_scene(scene)
    plan=json.loads(a.plan.read_text())
    actions=plan.get('actions',[])
    if plan.get('status')!='success' or not 1<=len(actions)<=2:
        p.error('Provide a successful one- or two-relocation plan')
    ids={o['id'] for o in scene['movable']}
    for action in actions:
        xy=action['destination_xy_m']
        if action['object_id'] not in ids or len(xy)!=2 or not all(map(math.isfinite,xy)):
            p.error('Invalid relocation action')
        if action.get('grasp_id','top_down_v1')!='top_down_v1' or action.get('approach_id','nearby_stance_v1')!='nearby_stance_v1':
            p.error('Unsupported grasp or approach')
    scene['movable'].sort(key=lambda o:o['id']!=actions[0]['object_id'])
    scene['planner_parked_robot']=deepcopy(scene['robot'])
    configure_working_stance(scene,actions[0]['destination_xy_m'],len(actions)==1)
    out=a.output_root/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    (out/'scene.json').write_text(json.dumps(scene,indent=2))
    render_scene(scene,out,live_session=lambda env:run_live(env,scene,plan,out))


if __name__=='__main__':
    main()
