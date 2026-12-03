"""Sample Fetch's nominal joint trajectory against room boxes using MPLib 0.1.1."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import math
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from mplib.pymp.collision_detection import fcl
from walking_access.simulation.fetch_executor import ARM_NAMES, ArmModel, pose_vector
from walking_access.simulation.room_env import choose_retreat, finger_vertices, placement_path

JOINTS = ['root_x_axis_joint','root_y_axis_joint','root_z_rotation_joint','torso_lift_joint',
          'head_pan_joint','shoulder_pan_joint','head_tilt_joint','shoulder_lift_joint',
          'upperarm_roll_joint','elbow_flex_joint','forearm_roll_joint','wrist_flex_joint',
          'wrist_roll_joint','r_gripper_finger_joint','l_gripper_finger_joint']
FINGERS = JOINTS[-2:]
PADS = {'r_gripper_finger_link','l_gripper_finger_link'}
SUPPORT = {'base_link','l_wheel_link','r_wheel_link'}


class Rejected(Exception):
    pass


def matrix(xyz, rotation=None):
    t = np.eye(4)
    t[:3,3] = xyz
    if rotation is not None:
        t[:3,:3] = rotation
    return t


@lru_cache(maxsize=2)
def geometry(urdf):
    root = ET.parse(urdf).getroot()
    links = [SimpleNamespace(name=e.attrib['name']) for e in root.findall('link')]
    vertices = finger_vertices(urdf, links)
    solids = {}
    for name, points in vertices.items():
        hull = ConvexHull(points)
        # Compact and orient triangles outwards for FCL solid containment.
        ids, faces = np.unique(hull.simplices, return_inverse=True)
        faces = faces.reshape(-1,3)
        pts = points[ids]
        a,b,c = pts[faces].transpose(1,0,2)
        flip = (np.cross(b-a,c-a)*hull.equations[:,:3]).sum(axis=1) < 0
        faces[flip] = faces[flip][:,[0,2,1]]
        solids[name] = fcl.Convex(pts, faces.astype(np.int32))
    joints = []
    for j in root.findall('joint'):
        origin = j.find('origin')
        attrs = {} if origin is None else origin.attrib
        xyz = np.fromstring(attrs.get('xyz','0 0 0'),sep=' ')
        rpy = np.fromstring(attrs.get('rpy','0 0 0'),sep=' ')
        axis = j.find('axis')
        joints.append((j.get('name'),j.get('type'),j.find('parent').get('link'),
                       j.find('child').get('link'),matrix(xyz,Rotation.from_euler('xyz',rpy).as_matrix()),
                       np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else None))
    return vertices, solids, joints


class Screen:
    def __init__(self, scene, action, urdf, q0, root_pose, cube_pose, trace, object_poses):
        self.scene = scene
        self.action = action
        self.vertices, solids, self.tree = geometry(str(urdf))
        self.robot = {n:fcl.CollisionObject(s) for n,s in solids.items()}
        self.q = dict(q0)
        self.root = root_pose
        self.trace = trace
        self.request = fcl.CollisionRequest()
        self.blocks = {}
        for obj in scene['fixed'] + scene['movable']:
            name = obj['id']
            t = object_poses.get(name, matrix(obj['center_m']))
            shape = fcl.CollisionObject(fcl.Box(obj['size_m']))
            shape.set_transformation(pose_vector(t))
            self.blocks[name] = shape
        self.obj = self.blocks.pop(action['object_id'])
        self.cube = cube_pose.copy()
        self.ik = ArmModel(Path(urdf).with_name('fetch_torso_up.urdf'))
        self.offset = None
        self.samples = 0

    def poses(self):
        frames = {'root':self.root}
        for name,kind,parent,child,origin,axis in self.tree:
            frame = frames[parent] @ origin
            if kind != 'fixed':
                value = self.q[name]
                if kind == 'prismatic':
                    frame[:3,3] += frame[:3,:3] @ (axis*value)
                else:
                    frame[:3,:3] = frame[:3,:3] @ Rotation.from_rotvec(axis*value).as_matrix()
            frames[child] = frame
        return frames

    def contact(self, a, b):
        return fcl.collide(a,b,self.request).is_collision()

    def sample(self, stage, allow_pads=False):
        frames = self.poses()
        if self.offset is not None:
            self.cube = frames['gripper_link'] @ self.offset
        self.obj.set_transformation(pose_vector(self.cube))
        self.samples += 1
        for name,shape in self.robot.items():
            t = frames[name]
            shape.set_transformation(pose_vector(t))
            if name not in SUPPORT and (self.vertices[name] @ t[2,:3]).min()+t[2,3] < -1e-6:
                raise Rejected(f'{stage}: {name} / floor')
            if not (allow_pads and name in PADS) and self.contact(shape,self.obj):
                raise Rejected(f'{stage}: {name} / {self.action["object_id"]}')
            for other,block in self.blocks.items():
                if self.contact(shape,block):
                    raise Rejected(f'{stage}: {name} / {other}')
        if self.offset is not None:
            for other,block in self.blocks.items():
                if self.contact(self.obj,block):
                    raise Rejected(f'{stage}: payload / {other}')
            half = np.array(next(o['size_m'] for o in self.scene['movable']
                                 if o['id']==self.action['object_id']))/2
            if self.cube[2,3]-abs(self.cube[2,:3])@half < -.0005:
                raise Rejected(f'{stage}: payload / floor')

    def segment(self, stage, target, pads=False):
        self.trace.append(dict(stage=stage, target_joints=dict(target)))
        start = {n:self.q[n] for n in target}
        count = max(1, max(math.ceil(abs(v-start[n]) /
                    (.002 if n in FINGERS or n=='torso_lift_joint' else .02))
                    for n,v in target.items()))
        for f in np.linspace(0,1,count+1)[1:]:
            self.q.update({n:start[n]+f*(v-start[n]) for n,v in target.items()})
            self.sample(stage,pads)

    def run(self, retreat):
        obj = next(o for o in self.scene['movable'] if o['id']==self.action['object_id'])
        self.sample('initial')
        self.segment('open and lower torso', {**dict.fromkeys(FINGERS,.05),'torso_lift_joint':.005})
        torso = self.poses()['torso_lift_link']
        seed = np.array([self.q[n] for n in ARM_NAMES])
        target = matrix(self.cube[:3,3]+[0,0,.16], Rotation.from_euler('y',np.pi/2).as_matrix())
        grasp_z = max(self.vertices[n][:,0].max() for n in PADS)+.012
        def reach(stage, pose, restarts=False, pads=False):
            nonlocal seed
            seed = self.ik.solve(pose,seed,torso,restarts)
            self.segment(stage,dict(zip(ARM_NAMES,seed)),pads)
        reach('approach',target,True)
        for z in np.linspace(target[2,3],grasp_z,1+math.ceil((target[2,3]-grasp_z)/.005))[1:]:
            target[2,3]=z
            reach('descend',target,pads=True)
        self.segment('close',dict.fromkeys(FINGERS,0.),True)
        self.offset=np.linalg.inv(self.poses()['gripper_link']) @ self.cube
        for z in np.linspace(grasp_z,grasp_z+.12,13)[1:]:
            target[2,3]=z
            reach('lift',target,pads=True)
        tcp=self.poses()['gripper_link']
        carry=tcp.copy()
        carry[:2,3]+=np.asarray(self.action['destination_xy_m'])-self.cube[:2,3]
        release=carry.copy()
        release[2,3]=obj['center_m'][2]+.003-(tcp[:3,:3] @ self.offset[:3,3])[2]
        arm_retreat=release.copy()
        arm_retreat[2,3]+=.12
        for stage,a,b in [('transport',tcp,carry),('lower',carry,release),('arm retreat',release,arm_retreat)]:
            if stage=='arm retreat':
                self.offset=None
                self.cube[2,3]=obj['center_m'][2]
                self.segment('release',dict.fromkeys(FINGERS,.05),True)
            for _,seed in placement_path(self.ik,a,b,seed,torso,stage,{'max_joint_step_rad':0.}):
                self.segment(stage,dict(zip(ARM_NAMES,seed)),True)
        if retreat:
            frames=self.poses()
            boxes=[]
            for name,v in self.vertices.items():
                t=frames[name]
                pts=v@t[:3,:3].T+t[:3,3]
                boxes.append((pts.min(axis=0),pts.max(axis=0)))
            after=deepcopy(self.scene)
            next(o for o in after['movable'] if o['id']==obj['id'])['center_m']=self.cube[:3,3].tolist()
            base=frames['base_link']
            end=choose_retreat(after,base,boxes)
            delta=end-base[:2,3]
            self.trace.append(dict(stage='base retreat',translation_xy_m=delta.tolist()))
            start=self.root.copy()
            for f in np.linspace(0,1,1+math.ceil(np.linalg.norm(delta)/.01))[1:]:
                self.root=start.copy()
                self.root[:2,3]+=f*delta
                self.sample('base retreat')
        return self.samples


def screen(scene,action,urdf,q,root,cube,retreat=True,object_poses=None):
    start=time.perf_counter()
    trace=[]
    result=dict(scope='sampled_nominal_articulated_environment_and_payload',
                trajectory=trace, initial_joints=dict(q), root_pose=root.tolist(),
                initial_cube_pose=cube.tolist(), urdf=str(urdf))
    try:
        model=Screen(scene,action,urdf,q,root,cube,trace,object_poses or {})
        result['samples']=model.run(retreat)
        status,reason='passed','Nominal sampled trajectory passed'
    except Rejected as exc:
        status,reason='rejected',str(exc)
    except RuntimeError as exc:
        reason=str(exc)
        status='rejected' if reason.startswith(('IK failed','Placement IK failed','Straight retreat','No route-clearing')) else 'unknown'
    except Exception as exc:
        status,reason='unknown',str(exc)
    result.update(status=status,reason=reason,duration_s=time.perf_counter()-start)
    return result


def check_articulated(scene,action):
    """Angelica's check_preflight(scene, action) protocol, single nearby reset."""
    start=time.perf_counter()
    from walking_access.simulation.preflight import check_preflight
    basic=check_preflight(scene,action)
    if basic['status']!='passed':
        return basic
    try:
        from mani_skill.agents.robots.fetch.fetch import Fetch
        from walking_access.simulation.room_env import configure_working_stance
        copy=deepcopy(scene)
        configure_working_stance(copy,action['destination_xy_m'],True)
        q=dict(zip(JOINTS, map(float, Fetch.keyframes['rest'].qpos), strict=True))
        obj=next(o for o in copy['movable'] if o['id']==action['object_id'])
        result=screen(copy,action,Fetch.urdf_path,q,matrix(copy['robot']['root_xyz_m']),matrix(obj['center_m']))
    except Exception as exc:
        result=dict(status='unknown',reason=str(exc),scope='articulated_setup')
    result['duration_s']=time.perf_counter()-start
    return result


def live_arm_guard(task, scene, action):
    """Recheck actual arm commands, including IK corrections, from measured state."""
    from walking_access.simulation.fetch_executor import array, transform
    agent = task.agent
    names = [j.name for j in agent.robot.get_active_joints()]
    active = action['object_id']
    poses = {o['id']: transform(task.objects[o['id']].pose) for o in scene['movable']}
    model = Screen(scene, action, agent.urdf_path,
                   dict(zip(names, array(agent.robot.get_qpos()).reshape(-1))),
                   transform(agent.robot.pose), poses[active], [], poses)

    def guard(stage, arm_goal):
        model.q.update(zip(names, array(agent.robot.get_qpos()).reshape(-1)))
        model.root = transform(agent.robot.pose)
        model.cube = transform(task.objects[active].pose)
        for obj in scene['movable']:
            name = obj['id']
            if name != active:
                model.blocks[name].set_transformation(pose_vector(transform(task.objects[name].pose)))
        model.offset = (np.linalg.inv(transform(agent.tcp.pose)) @ model.cube
                        if stage in ('lift', 'verify hold', 'transport', 'lower') else None)
        pads = stage in ('descend', 'close', 'lift', 'verify hold', 'transport', 'lower', 'release', 'retreat')
        model.segment(stage, dict(zip(ARM_NAMES, arm_goal)), pads)
        model.trace.clear()
    return guard
