"""Fetch pick/place prototype for ManiSkill 3.0.1, CPU physics, one environment.

Uses URDF-based numerical IK and interpolated joint commands.
--check-transport adds MPLib collision checking/RRT planning ONLY during
transport and lowering of the already-grasped cube. Do not count its results as accessibility-planner experiments.
Obstacle diagnostics: --scenario blocked-transport or blocked-destination.
These enable collision checking and default to a 30 cm sideways relocation.
The static obstacle is present from the start in both physics and planning.
Only the cube and goal are repositioned, once immediately after reset.
Installed robot assets and the robot's state are never rewritten/teleported.

Run --mode lift first to check the successful grasp-height configuration, then
--mode place (default) for a 10 cm move in world +Y. Conservative speed is default;
--fast enables the previously proposed 5 movement / 3 settling step minimums.
Use --no-video for computation-only runs. --help does not import ManiSkill.
Output includes result.json and optionally execution.gif, in a fresh directory.
Placement success uses our own release/settling checks, not PickCube's success.
No walking-route or mobile-base claims. Collision checks are sampled, with
packaged self-collision exclusions; contact-rich grasp/release are not checked.
"""
from pathlib import Path
import argparse
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
import json
import os
import shutil
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ARM_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint",
    "elbow_flex_joint", "forearm_roll_joint", "wrist_flex_joint",
    "wrist_roll_joint",
]


def array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def transform(pose):
    return array(pose.to_transformation_matrix()).reshape(-1, 4, 4)[0].copy()


def translation_waypoints(start, end, spacing=0.01):
    """Constant-orientation Cartesian waypoints; no collision checking."""
    if spacing <= 0 or not np.isfinite(start).all() or not np.isfinite(end).all():
        raise ValueError("Finite poses and positive spacing are required.")
    if not np.allclose(start[:3, :3], end[:3, :3], atol=1e-7):
        raise ValueError("Translation waypoints require constant orientation.")
    count = max(1, int(np.ceil(np.linalg.norm(end[:3, 3] - start[:3, 3]) / spacing)))
    poses = []
    for fraction in np.linspace(0, 1, count + 1)[1:]:
        pose = start.copy()
        pose[:3, 3] = start[:3, 3] + fraction * (end[:3, 3] - start[:3, 3])
        poses.append(pose)
    return poses


def placement_check(position, destination, linear_velocity, angular_velocity,
                    grasped, tcp_position, fingers_open):
    """One observed sample. Require several passing samples after retreat.

    At-rest center height is a support proxy on the known tabletop, not a
    general collision/contact test. Cube yaw is not a placement requirement.
    """
    position, destination = np.asarray(position), np.asarray(destination)
    values = np.r_[position, destination, linear_velocity, angular_velocity, tcp_position]
    if not np.isfinite(values).all():
        return {"passed": False, "reason": "non-finite state"}
    xy_error = float(np.linalg.norm(position[:2] - destination[:2]))
    height_error = float(abs(position[2] - destination[2]))
    speed = float(np.linalg.norm(linear_velocity))
    angular_speed = float(np.linalg.norm(angular_velocity))
    separation = float(np.linalg.norm(np.asarray(tcp_position) - position))
    checks = dict(within_xy_tolerance=xy_error <= 0.02,
                  at_table_height=height_error <= 0.005,
                  settled=speed <= 0.01 and angular_speed <= 0.15,
                  released=not bool(grasped), fingers_open=bool(fingers_open),
                  gripper_retreated=separation >= 0.08)
    return dict(passed=all(checks.values()), checks=checks, xy_error_m=xy_error,
                height_error_m=height_error, linear_speed_m_s=speed,
                angular_speed_rad_s=angular_speed, tcp_separation_m=separation)


class ArmModel:
    def __init__(self, urdf):
        joints = {j.attrib["name"]: j for j in ET.parse(urdf).getroot().findall("joint")}
        self.origins, self.axes, lower, upper = [], [], [], []
        for name in ARM_NAMES + ["gripper_axis"]:
            joint = joints[name]
            origin = joint.find("origin")
            matrix = np.eye(4)
            if origin is not None:
                matrix[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                matrix[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            self.origins.append(matrix)
            self.axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            if name in ARM_NAMES:
                limit = joint.find("limit")
                # Finite numerical search interval for continuous joints.
                lower.append(float(limit.get("lower", str(-2 * np.pi))))
                upper.append(float(limit.get("upper", str(2 * np.pi))))
        self.lower, self.upper = np.array(lower), np.array(upper)

    def fk(self, q, torso):
        result = torso.copy()
        for i, origin in enumerate(self.origins):
            result = result @ origin
            if i < 7:
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(self.axes[i] * q[i]).as_matrix()
                result = result @ rotation
        return result

    def solve(self, target, seed, torso, restarts=False):
        def residual(q):
            actual = self.fk(q, torso)
            rotation_error = Rotation.from_matrix(
                target[:3, :3].T @ actual[:3, :3]
            ).as_rotvec()
            return np.r_[actual[:3, 3] - target[:3, 3], 0.3 * rotation_error]

        seeds = [np.clip(seed, self.lower + 1e-8, self.upper - 1e-8)]
        if restarts:
            rng = np.random.default_rng(0)
            seeds += [rng.uniform(np.maximum(self.lower, -np.pi),
                                  np.minimum(self.upper, np.pi)) for _ in range(12)]
        candidates = []
        for start in seeds:
            solution = least_squares(residual, start, bounds=(self.lower, self.upper),
                                     max_nfev=250)
            error = residual(solution.x)
            if np.linalg.norm(error[:3]) < 0.001 and np.linalg.norm(error[3:]) / 0.3 < 0.01:
                candidates.append(solution.x)
                if len(seeds) == 1:
                    break
        if not candidates:
            raise RuntimeError("IK failed: no accurate pose solution found; no motion sent.")
        return min(candidates, key=lambda q: np.linalg.norm(q - seed))


def pose_vector(matrix):
    """4x4 transform to MPLib's xyz + wxyz convention."""
    xyzw = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return np.r_[matrix[:3, 3], xyzw[3], xyzw[:3]]


def frozen_fetch_urdf(source, output, joint_positions, cube_in_tcp, cube_size):
    """Copy assets by reference; bake non-arm joints into their fixed origins.

    Include the held cube as an ordinary fixed robot link so both self and
    environment checks include it. Only its intended gripper contacts are exempt.
    """
    source, output = Path(source).resolve(), Path(output)
    tree = ET.parse(source)
    root = tree.getroot()
    for visual in list(root.findall('link/visual')):
        for link in root.findall('link'):
            if visual in list(link):
                link.remove(visual)
    import trimesh
    mesh_dir = output.resolve().parent / 'collision_meshes'
    mesh_dir.mkdir(exist_ok=True)
    for index, mesh in enumerate(root.findall('.//mesh')):
        filename = mesh.get('filename').removeprefix('package://')
        path = (source.parent / filename).resolve()
        if not path.is_file():
            raise RuntimeError(f'Missing collision mesh: {path}')
        # MPLib 0.1.1 expects an additional .convex.stl file for each mesh.
        # Generate these only in this run directory; never modify installed assets.
        copied = mesh_dir / f'{index}_{path.name}'
        shutil.copyfile(path, copied)
        hull_path = Path(str(copied) + '.convex.stl')
        trimesh.load(str(path), force='mesh').convex_hull.export(str(hull_path))
        mesh.set('filename', os.path.relpath(copied, output.resolve().parent))
    fixed_edges, adjacent = [], []
    for joint in root.findall('joint'):
        parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
        adjacent.append((parent, child))
        name, kind = joint.get('name'), joint.get('type')
        if name in ARM_NAMES and kind == 'continuous':
            # MPLib 0.1.1 cannot initialize OMPL with continuous revolute joints.
            # Restrict planning to a half-turn either side of the measured pose
            # (within IK limits), avoiding equivalent goals requiring full turns.
            joint.set('type', 'revolute')
            limit = joint.find('limit')
            if limit is None:
                limit = ET.SubElement(joint, 'limit', effort='100', velocity='1')
            center = float(joint_positions[name])
            limit.set('lower', str(max(-2 * np.pi, center - np.pi)))
            limit.set('upper', str(min(2 * np.pi, center + np.pi)))
        if name not in ARM_NAMES:
            if kind != 'fixed':
                if kind not in ('revolute', 'continuous', 'prismatic') or name not in joint_positions:
                    raise RuntimeError(f'Cannot freeze joint {name} ({kind}).')
                origin = joint.find('origin')
                if origin is None:
                    origin = ET.SubElement(joint, 'origin')
                rotation = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
                xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                axis = np.fromstring(joint.find('axis').get('xyz', '1 0 0'), sep=' ')
                q = joint_positions[name]
                if kind == 'prismatic':
                    xyz += rotation.apply(axis * q)
                else:
                    rotation = rotation * Rotation.from_rotvec(axis * q)
                origin.set('xyz', ' '.join(map(str, xyz)))
                origin.set('rpy', ' '.join(map(str, rotation.as_euler('xyz'))))
                joint.set('type', 'fixed')
                for tag in ('axis', 'limit', 'dynamics', 'mimic', 'safety_controller', 'calibration'):
                    for element in joint.findall(tag):
                        joint.remove(element)
            fixed_edges.append((parent, child))
    # Preserve the packaged exclusions; add only adjacent or rigidly connected pairs.
    original_srdf = source.with_suffix('.srdf')
    if not original_srdf.is_file():
        raise RuntimeError(f'Missing packaged self-collision exclusions: {original_srdf}')
    srdf_root = ET.Element('robot', name=root.get('name', 'fetch'))
    exclusions = {tuple(sorted((e.get('link1'), e.get('link2'))))
                  for e in ET.parse(original_srdf).getroot().findall('disable_collisions')}
    exclusions.update(tuple(sorted(pair)) for pair in adjacent)
    groups = {link.get('name'): {link.get('name')} for link in root.findall('link')}
    for a, b in fixed_edges:
        merged = groups[a] | groups[b]
        for name in merged:
            groups[name] = merged
    for group in groups.values():
        exclusions.update(tuple(sorted((a, b))) for a in group for b in group if a != b)
    link = ET.SubElement(root, 'link', name='carried_cube')
    collision = ET.SubElement(link, 'collision')
    geometry = ET.SubElement(collision, 'geometry')
    ET.SubElement(geometry, 'box', size=' '.join(map(str, cube_size)))
    joint = ET.SubElement(root, 'joint', name='carried_cube_joint', type='fixed')
    ET.SubElement(joint, 'parent', link='gripper_link')
    ET.SubElement(joint, 'child', link='carried_cube')
    ET.SubElement(joint, 'origin', xyz=' '.join(map(str, cube_in_tcp[:3, 3])),
                  rpy=' '.join(map(str, Rotation.from_matrix(cube_in_tcp[:3, :3]).as_euler('xyz'))))
    for name in ('gripper_link', 'l_gripper_finger_link', 'r_gripper_finger_link'):
        exclusions.add(tuple(sorted(('carried_cube', name))))
    for a, b in sorted(exclusions):
        ET.SubElement(srdf_root, 'disable_collisions', link1=a, link2=b, reason='Packaged or structural or grasp contact')
    tree.write(output, encoding='utf-8', xml_declaration=True)
    srdf_path = output.with_suffix('.srdf')
    ET.ElementTree(srdf_root).write(srdf_path, encoding='utf-8', xml_declaration=True)
    return str(output), str(srdf_path), len(exclusions)


class TransportPlanner:
    """MPLib 0.1.1 planning for the fixed-base, already-held-object phase only.

    Checks are discretized at <=0.01 rad per joint, not continuous guarantees.
    No fallback to unchecked execution. Grasp/release contact is outside scope.
    """
    def __init__(self, urdf, srdf, root_pose, joint_positions, tcp_pose,
                 environment_meshes, timestep, log, environment_boxes=()):
        from mplib import Planner
        from mplib.pymp.collision_detection import fcl
        self.planner = Planner(urdf=urdf, srdf=srdf, move_group='gripper_link',
                               user_joint_names=ARM_NAMES,
                               joint_vel_limits=np.full(7, 0.4),
                               joint_acc_limits=np.full(7, 0.8))
        self.log, self.timestep = log, timestep
        self.root_pose = root_pose.copy()
        self.frozen = {k: v for k, v in joint_positions.items() if k not in ARM_NAMES}
        if list(self.planner.user_joint_names) != ARM_NAMES or list(self.planner.move_group_joint_indices) != list(range(7)):
            raise RuntimeError('MPLib arm joint order differs from the executor.')
        self.planner.set_base_pose(pose_vector(root_pose))
        q = np.array([joint_positions[n] for n in ARM_NAMES])
        pin = self.planner.pinocchio_model
        pin.compute_forward_kinematics(q)
        raw = np.asarray(pin.get_link_pose(self.planner.move_group_link_id))
        predicted = np.eye(4)
        predicted[:3, 3] = raw[:3]
        predicted[:3, :3] = Rotation.from_quat(raw[[4, 5, 6, 3]]).as_matrix()
        predicted = root_pose @ predicted
        error = np.linalg.norm(predicted[:3, 3] - tcp_pose[:3, 3])
        angle = np.linalg.norm(Rotation.from_matrix(predicted[:3, :3].T @ tcp_pose[:3, :3]).as_rotvec())
        log['model_position_error_m'], log['model_rotation_error_rad'] = float(error), float(angle)
        if error > 0.002 or angle > 0.01:
            raise RuntimeError('Frozen collision-model FK does not match simulation.')
        self.geometries = []  # Retain native objects for the lifetime of the planner.
        for name, vertices, faces in environment_meshes:
            mesh = fcl.BVHModel()
            mesh.beginModel(len(faces), len(vertices))
            mesh.addSubModel(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int32))
            mesh.endModel()
            obj = fcl.CollisionObject(mesh)
            self.geometries.append((mesh, obj))
            self.planner.set_normal_object(name, obj)
        for spec in environment_boxes:
            # Solid primitives detect containment as well as surface crossings.
            geometry = fcl.Box(np.asarray(spec['full_size_m']) + 2 * spec.get('planning_padding_m', 0.0))
            obj = fcl.CollisionObject(geometry, np.asarray(spec['center_m']))
            self.geometries.append((geometry, obj))
            self.planner.set_normal_object(spec['name'], obj)
        if not self.geometries:
            raise RuntimeError('No environment collision geometry exported.')
        log['environment_objects'] = [x[0] for x in environment_meshes] + [x['name'] for x in environment_boxes]
        log['segments'] = []

    def check(self, q):
        collisions = self.planner.check_for_self_collision(qpos=q) + self.planner.check_for_env_collision(qpos=q)
        return [{key: str(getattr(c, key, '')) for key in
                 ('collision_type', 'object_name1', 'object_name2', 'link_name1', 'link_name2')}
                for c in collisions]

    def first_collision(self, path):
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 7 or not np.isfinite(path).all() or len(path) < 1:
            raise RuntimeError('Invalid joint path.')
        for i in range(max(1, len(path) - 1)):
            a, b = path[i], path[min(i + 1, len(path) - 1)]
            count = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.01)))
            for t in np.linspace(0, 1, count + 1):
                collisions = self.check(a + t * (b - a))
                if collisions:
                    return {'segment': i, 'fraction': float(t), 'pairs': collisions}
        return None

    def plan(self, start, target, direct, joint_positions, root_pose, stage):
        # A frozen-base model is only valid while the actual frozen joints stay put.
        drift = {n: float(abs(joint_positions[n] - value)) for n, value in self.frozen.items()}
        if max(drift.values(), default=0) > 0.003 or not np.allclose(root_pose, self.root_pose, atol=0.001):
            raise RuntimeError('Non-arm state drifted beyond the frozen collision model tolerance.')
        record = {'stage': stage, 'status': 'checking', 'method': 'direct', 'frozen_joint_max_drift': max(drift.values(), default=0)}
        self.log['segments'].append(record)
        for label, q in [('start', start), ('goal', target)]:
            limits = self.planner.joint_limits
            if np.any(q < limits[:, 0] - 1e-7) or np.any(q > limits[:, 1] + 1e-7):
                record.update(status='unknown', reason=f'{label} outside bounded planning joint range')
                raise RuntimeError('Requested state is outside this bounded planning model; no movement sent.')
            collisions = self.check(q)
            if collisions:
                record.update(status='rejected', reason=f'{label} collision', pairs=collisions)
                raise RuntimeError(f'Collision planner rejected {label}; see collision_planning in result.json.')
        blocked = self.first_collision(np.vstack([start, direct]))
        record['direct_collision'] = blocked
        if blocked is None:
            record.update(status='validated', command_count=len(direct))
            return direct
        record['method'] = 'RRTConnect'
        print('  Direct joint path blocked; searching with RRTConnect...', flush=True)
        # Use the raw OMPL polyline. MPLib's TOPP spline can round corners
        # into obstacles even when its original path was clear.
        self.planner.planning_world.set_use_point_cloud(False)
        self.planner.planning_world.set_use_attach(False)
        self.planner.robot.set_qpos(start.copy(), True)
        record['attempts'] = []
        for attempt in range(3):
            status, path = self.planner.planner.plan(start.copy(), [target.copy()],
                range=0.05, time=1.5, fixed_joints=set(), planner_name='RRTConnect',
                no_simplification=True, verbose=False)
            diagnostic = {'status': str(status)}
            record['attempts'].append(diagnostic)
            if status != 'Exact solution':
                continue
            path = np.asarray(path)
            if not np.allclose(path[0], start, atol=1e-5) or not np.allclose(path[-1], target, atol=1e-5):
                diagnostic['rejected_endpoint'] = 'Planner changed a joint-angle branch'
                continue
            path = np.vstack([start, path, target])
            collision = self.first_collision(path)
            if collision:
                diagnostic['rejected_collision'] = collision
                continue
            # Shorten the raw RRT polyline only where a dense collision check
            # approves the straight shortcut. Avoid stopping at hundreds of nodes.
            diagnostic['raw_waypoints'] = len(path)
            compact = [path[0]]
            index, shortcut_checks = 0, 0
            while index < len(path) - 1:
                next_index = index + 1
                if shortcut_checks < 200:
                    for candidate in range(len(path) - 1, index + 1, -1):
                        shortcut_checks += 1
                        if self.first_collision([path[index], path[candidate]]) is None:
                            next_index = candidate
                            break
                        if shortcut_checks >= 200:
                            break
                compact.append(path[next_index])
                index = next_index
            path = np.asarray(compact)
            diagnostic['shortcut_waypoints'] = len(path)
            # Smooth time scaling on each straight segment preserves geometry.
            # Stop at corners: nominal peak speed <=0.4 rad/s, acceleration <=0.8 rad/s^2.
            commands = []
            for a, b in zip(path[:-1], path[1:]):
                delta = float(np.max(np.abs(b - a)))
                if delta < 1e-10:
                    continue
                duration = max(1.5 * delta / 0.4, np.sqrt(6 * delta / 0.8))
                count = max(2, int(np.ceil(duration / self.timestep)))
                for fraction in np.linspace(0, 1, count + 1)[1:]:
                    weight = fraction * fraction * (3 - 2 * fraction)
                    commands.append(a + weight * (b - a))
            if not commands:
                commands = [target.copy()]
            commands = np.asarray(commands)
            collision = self.first_collision(np.vstack([start, commands]))
            if collision:
                diagnostic['rejected_command_collision'] = collision
                continue
            record.update(status='validated', command_count=len(commands), retiming='per-segment smoothstep')
            return commands
        record.update(status='unknown', reason='No candidate passed final collision validation')
        raise RuntimeError('No validated path found after three bounded attempts; no movement sent. Feasibility remains unknown.')



def obstacle_spec(scenario, start_xy, destination_xy):
    """Fixed diagnostic geometry, specified in world metres; full box dimensions."""
    if scenario == "baseline":
        return None
    start, destination = np.asarray(start_xy), np.asarray(destination_xy)
    if np.linalg.norm(destination - start) < 0.25:
        raise ValueError("Obstacle tests require at least 25 cm between pickup and destination.")
    if scenario == "blocked-transport":
        center = (start + destination) / 2
        size = [0.06, 0.04, 0.17]
    elif scenario == "blocked-destination":
        center = destination
        size = [0.06, 0.06, 0.07]
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return dict(name="test_obstacle", full_size_m=size, planning_padding_m=0.005,
                center_m=[float(center[0]), float(center[1]), size[2] / 2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["baseline", "blocked-transport", "blocked-destination"],
                        default="baseline", help="Obstacle diagnostics automatically enable --check-transport.")
    parser.add_argument("--mode", choices=["lift", "place"], default="place")
    parser.add_argument("--cube-x", type=float, default=-0.35)
    parser.add_argument("--cube-y", type=float, default=0.05)
    parser.add_argument("--destination-x", type=float, default=None)
    parser.add_argument("--destination-y", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-transport", action="store_true",
                        help="Collision-check transport/lowering; use RRTConnect if direct path is blocked.")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.scenario != "baseline":
        args.check_transport = True
    if args.check_transport and args.mode != "place":
        parser.error("--check-transport requires --mode place.")
    if args.destination_x is None:
        args.destination_x = args.cube_x
    if args.destination_y is None:
        args.destination_y = args.cube_y + (0.10 if args.scenario == "baseline" else 0.30)
    if not np.isfinite([args.cube_x, args.cube_y, args.destination_x, args.destination_y]).all():
        parser.error("Cube and destination coordinates must be finite.")
    if args.mode == "place" and np.linalg.norm(
        [args.destination_x - args.cube_x, args.destination_y - args.cube_y]
    ) < 0.05:
        parser.error("Use a destination at least 5 cm from the start for this relocation demo.")
    try:
        obstacle_config = obstacle_spec(args.scenario, [args.cube_x, args.cube_y],
                                       [args.destination_x, args.destination_y])
    except ValueError as error:
        parser.error(str(error))
    if args.output_dir is None:
        args.output_dir = Path("outputs/fetch_executor") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "result.json").exists():
        parser.error("Output already contains result.json; choose a fresh output directory.")
    report = {"schema_version": 3, "success": False, "lift_success": False,
              "stage": "setup", "failure_stage": None, "mode": args.mode,
              "collision_aware_planner": False,
              "collision_planning_requested": args.check_transport,
              "feasibility_status": "unknown", "seed": args.seed,
              "action": {"object_id": "cube", "placement_id": "table_destination",
                         "destination_xy_m": [args.destination_x, args.destination_y]},
              "configuration": {"grasp_offset_m": 0.01, "lift_distance_m": 0.12,
                                "fast": args.fast, "control_mode": "pd_joint_pos",
                                "backend": "cpu"},
              "limitations": ["no collision-aware planning", "tabletop cube only",
                              "stationary base", "placement height is a support proxy"]}
    report["scenario"] = args.scenario
    report["obstacle"] = obstacle_config
    report["test_passed"] = None if args.scenario == "baseline" else False
    report["test_outcome"] = "not_completed"
    report["transport_started"] = False
    report["obstacle_contact"] = {"threshold_n": 0.1, "peak_force_n": 0.0, "detected": False}
    if args.check_transport:
        report["limitations"] = ["collision checks cover transport/lowering only",
            "sampled checks at <=0.01 rad per joint, not continuous collision guarantees",
            "fixed base/body/fingers and rigid grasp assumed",
            "packaged Fetch self-collision exclusions retained",
            "ground support excluded; table collision geometry included",
            "convex robot mesh approximation; no general robot/table clearance margin",
            "test obstacle inflated by 5 mm for planning; physical dimensions unchanged",
            "no walking-route or accessibility validation",
            "continuous arm joints bounded to +/-pi around measured pose within [-2pi, 2pi]",
            "simulation tracking can deviate from the validated nominal path",
            "seed controls scene reset; native RRT randomness is not seeded"]
    report["versions"] = {}
    for package in ["mani_skill", "numpy", "scipy", "sapien", "mplib"]:
        try:
            report["versions"][package] = version(package)
        except PackageNotFoundError:
            report["versions"][package] = "not installed"
    frames = []
    env = None
    steps = 0
    started = time.perf_counter()
    try:
        import gymnasium as gym
        import mani_skill.envs  # Registers environments.
        import sapien

        env = gym.make("PickCube-v1", robot_uids="fetch", control_mode="pd_joint_pos",
                       num_envs=1, obs_mode="state", sim_backend="cpu",
                       render_mode="rgb_array", max_episode_steps=12000 if args.scenario != "baseline" else 4000)
        env.reset(seed=args.seed)
        task, agent = env.unwrapped, env.unwrapped.agent
        names = [joint.name for joint in agent.robot.get_active_joints()]
        arm_ids = [names.index(name) for name in ARM_NAMES]
        body_ids = [names.index(name) for name in agent.body_joint_names]
        base_ids = [names.index(name) for name in agent.base_joint_names]
        finger_ids = [names.index(name) for name in agent.gripper_joint_names]
        controller = agent.controller.controllers
        if list(controller) != ["arm", "gripper", "body", "base"]:
            raise RuntimeError("Unexpected controller component order.")
        if [j.name for j in controller["arm"].joints] != ARM_NAMES:
            raise RuntimeError("Unexpected arm action order.")
        if env.action_space.shape[-1] != 13:
            raise RuntimeError("Expected 13 actions in pd_joint_pos mode.")
        if controller["arm"].config.normalize_action or controller["arm"].config.use_delta:
            raise RuntimeError("Expected absolute, unnormalized arm position commands.")

        def qpos():
            return array(agent.robot.get_qpos()).reshape(-1).copy()

        initial = qpos()
        report["initial_robot_state"] = {"joint_names": names, "qpos": initial.tolist(),
                                         "root_pose_wxyz": array(agent.robot.pose.raw_pose).reshape(-1).tolist()}
        body_target, base_start = initial[body_ids], initial[base_ids]
        model = ArmModel(agent.urdf_arm_ik_path)
        predicted = model.fk(initial[arm_ids], transform(agent.torso_lift_link.pose))
        observed = transform(agent.tcp.pose)
        position_error = float(np.linalg.norm(predicted[:3, 3] - observed[:3, 3]))
        rotation_error = float(np.linalg.norm(Rotation.from_matrix(
            predicted[:3, :3].T @ observed[:3, :3]).as_rotvec()))
        report["model_position_error_m"] = position_error
        report["model_rotation_error_rad"] = rotation_error
        print(f"Model check: {position_error * 1000:.3f} mm, {rotation_error:.6f} rad")
        if position_error > 0.002 or rotation_error > 0.01:
            raise RuntimeError("URDF and simulation disagree; stopping before movement.")

        # Controlled diagnostic scene: axis-aligned cube, closer to the fixed base.
        cube_z = float(array(task.cube.pose.p).reshape(-1, 3)[0, 2])
        destination = np.array([args.destination_x, args.destination_y, cube_z])
        report["requested_destination_m"] = destination.tolist()
        report["object_full_dimensions_m"] = [float(task.cube_half_size) * 2] * 3
        task.cube.set_pose(sapien.Pose([args.cube_x, args.cube_y, cube_z]))
        goal = destination if args.mode == "place" else np.array([args.cube_x, args.cube_y, cube_z + 0.12])
        task.goal_site.set_pose(sapien.Pose(goal))
        obstacle = None
        if obstacle_config is not None:
            builder = task.scene.create_actor_builder()
            half_size = np.asarray(obstacle_config["full_size_m"]) / 2
            builder.add_box_collision(half_size=half_size)
            builder.add_box_visual(half_size=half_size, material=sapien.render.RenderMaterial(base_color=[0.85, 0.15, 0.10, 1.0]))
            builder.initial_pose = sapien.Pose(obstacle_config["center_m"])
            obstacle = builder.build_static(name=obstacle_config["name"])
        obstacle_contact_bodies = list(agent.robot.get_links()) + [task.cube]
        gripper = 1.0
        carry_reference = None
        lost_grasp_steps = 0
        transport_planner = None

        def step(arm_target):
            nonlocal steps, lost_grasp_steps
            current = qpos()
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            action[..., :7] = arm_target
            action[..., 7] = gripper
            # Body uses normalized deltas even though the arm uses absolute qpos.
            action[..., 8:11] = np.clip((body_target - current[body_ids]) / 0.1, -0.1, 0.1)
            _, _, _, truncated, info = env.step(action)
            steps += 1
            if report["stage"] == "transport":
                report["transport_started"] = True
            if obstacle is not None:
                for body in obstacle_contact_bodies:
                    forces = array(task.scene.get_pairwise_contact_forces(body, obstacle)).reshape(-1, 3)
                    force = float(np.linalg.norm(forces, axis=1).max())
                    report["obstacle_contact"]["peak_force_n"] = max(
                        report["obstacle_contact"]["peak_force_n"], force)
                    if force > report["obstacle_contact"]["threshold_n"]:
                        report["obstacle_contact"].update(detected=True, body=body.name, step=steps)
                        report["test_outcome"] = "unexpected_obstacle_contact"
                        raise RuntimeError(f"Unexpected obstacle contact with {body.name}: {force:.3f} N.")
            if not args.no_video and steps % 2 == 0:
                frame = array(env.render())
                if frame.ndim == 4:
                    frame = frame[0]
                if frame.dtype != np.uint8:
                    frame = frame * 255 if frame.max() <= 1 else frame
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
                frames.append(frame.copy())
            if array(truncated).any():
                raise RuntimeError("Episode time limit reached.")
            drift = qpos()[base_ids] - base_start
            if np.linalg.norm(drift[:2]) > 0.01 or abs(drift[2]) > 0.02:
                raise RuntimeError("Base drift exceeded tolerance; inspect the video.")
            if abs(qpos()[names.index("torso_lift_joint")] - initial[names.index("torso_lift_joint")]) > 0.01:
                raise RuntimeError("Torso drift exceeded 1 cm; inspect the video.")
            if carry_reference is not None:
                tcp = transform(agent.tcp.pose)
                cube_now = array(task.cube.pose.p).reshape(-1, 3)[0]
                relative = tcp[:3, :3].T @ (cube_now - tcp[:3, 3])
                lost = (not bool(array(agent.is_grasping(task.cube)).all()) or
                        np.linalg.norm(relative - carry_reference) > 0.02)
                lost_grasp_steps = lost_grasp_steps + 1 if lost else 0
                if lost_grasp_steps >= 5:
                    raise RuntimeError("Grasp lost or object slipped >2 cm during transport/lowering.")
            return info

        def move_joints(target, tcp_target):
            start = qpos()[arm_ids]
            # Smooth interpolation, capped at ~0.02 rad per control step.
            count = max(5 if args.fast else 15,
                        int(np.ceil(1.5 * np.max(np.abs(target - start)) / 0.02)))
            fractions = np.linspace(0, 1, count + 1)[1:]
            weights = fractions * fractions * (3 - 2 * fractions)
            commands = start + weights[:, None] * (target - start)
            if transport_planner is not None:
                commands = transport_planner.plan(start, target, commands,
                    dict(zip(names, qpos())), transform(agent.robot.pose), report["stage"])
            for command in commands:
                step(command)
            def tracking_errors():
                actual = transform(agent.tcp.pose)
                distance = float(np.linalg.norm(actual[:3, 3] - tcp_target[:3, 3]))
                angle = float(np.linalg.norm(Rotation.from_matrix(
                    tcp_target[:3, :3].T @ actual[:3, :3]).as_rotvec()))
                joint_error = float(np.max(np.abs(qpos()[arm_ids] - target)))
                return actual, distance, angle, joint_error

            _, initial_distance, _, _ = tracking_errors()
            stable_steps = 0
            settled = False
            # Joint accuracy alone does not imply TCP accuracy. Hold the same
            # target until BOTH checks pass for several consecutive steps.
            for settle_index in range(80):
                step(target)
                actual, distance, angle, joint_error = tracking_errors()
                stable_steps = stable_steps + 1 if (
                    joint_error < 0.02 and distance <= 0.008 and angle <= 0.05
                ) else 0
                if stable_steps >= (3 if args.fast else 5):
                    settled = True
                    break
            diagnostic = {
                "stage": report["stage"], "target_tcp_position": tcp_target[:3, 3].tolist(),
                "actual_tcp_position": actual[:3, 3].tolist(),
                "position_error_before_settle_m": initial_distance,
                "position_error_m": distance, "rotation_error_rad": angle,
                "max_joint_error_rad": joint_error, "settle_steps": settle_index + 1,
                "target_arm_qpos": target.tolist(), "actual_arm_qpos": qpos()[arm_ids].tolist(),
                "settled": settled,
            }
            report.setdefault("motions", []).append(diagnostic)
            print(f"  target z={tcp_target[2, 3]:.3f} m; "
                  f"TCP error {initial_distance * 1000:.1f} -> {distance * 1000:.1f} mm; "
                  f"settle steps={settle_index + 1}", flush=True)
            if not settled:
                raise RuntimeError(
                    f"Tracking did not settle after 80 hold steps: {distance * 1000:.1f} mm, "
                    f"{angle:.3f} rad orientation, {joint_error:.3f} rad max joint error. "
                    "See the last motions entry in result.json."
                )

        def reach(target, restarts=False):
            current_arm = qpos()[arm_ids]
            solution = model.solve(target, current_arm,
                                   transform(agent.torso_lift_link.pose), restarts)
            if carry_reference is not None and np.max(np.abs(solution - current_arm)) > 0.35:
                raise RuntimeError("Live carry IK switches branches; no motion sent.")
            move_joints(solution, target)
            actual = transform(agent.tcp.pose)
            distance = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            angle = float(np.linalg.norm(Rotation.from_matrix(
                target[:3, :3].T @ actual[:3, :3]).as_rotvec()))
            if distance > 0.008 or angle > 0.05:
                raise RuntimeError(f"Pose tracking failed: {distance * 1000:.1f} mm, {angle:.3f} rad.")

        def stage(name):
            report["stage"] = name
            report.setdefault("stage_events", []).append(
                {"stage": name, "step": steps, "elapsed_wall_seconds": time.perf_counter() - started})
            print(f"\nStage: {name}", flush=True)

        stage("open and settle")
        for _ in range(25):
            step(initial[arm_ids])
        cube = array(task.cube.pose.p).reshape(-1, 3)[0].copy()
        if abs(cube[2] - cube_z) > 0.005 or np.linalg.norm(cube[:2] - [args.cube_x, args.cube_y]) > 0.01:
            raise RuntimeError("Cube did not remain supported at its reset location.")
        report["initial_cube_position"] = cube.tolist()

        stage("raise before reorientation")
        raised = transform(agent.tcp.pose)
        raised[2, 3] += 0.08
        reach(raised)

        stage("top-down approach")
        target = np.eye(4)
        target[:3, :3] = Rotation.from_euler("y", np.pi / 2).as_matrix()
        target[:3, 3] = cube + [0, 0, 0.18]
        reach(target, restarts=True)

        stage("descend")
        # User-validated fix: the last 1 cm of the old descent hit the table.
        for height in np.linspace(0.18, 0.01, 18)[1:]:
            target[:3, 3] = cube + [0, 0, height]
            reach(target)

        stage("close and check grasp")
        gripper = -1.0
        hold = qpos()[arm_ids]
        for _ in range(30):
            step(hold)
        if not bool(array(agent.is_grasping(task.cube)).all()):
            raise RuntimeError("No verified two-finger grasp; stopping before lift.")

        stage("lift")
        for height in np.linspace(0.01, 0.13, 13)[1:]:
            target[:3, 3] = cube + [0, 0, height]
            reach(target)

        stage("hold and verify")
        hold = qpos()[arm_ids]
        checks = []
        for _ in range(20):
            step(hold)
            rise = float(array(task.cube.pose.p).reshape(-1, 3)[0, 2] - cube[2])
            checks.append(bool(array(agent.is_grasping(task.cube)).all()) and rise >= 0.08)
        report["cube_rise_m"] = rise
        report["lift_success"] = bool(all(checks[-10:]))
        if not report["lift_success"]:
            raise RuntimeError("Cube was not held at least 8 cm above its starting height.")
        print("PASS: verified grasp and sustained cube lift.")
        if args.mode == "lift":
            report["success"] = True
            return

        # Measure the actual held-object offset instead of assuming the TCP is
        # at the cube center. Keep the proven downward orientation for all moves.
        held_tcp = transform(agent.tcp.pose)
        held_cube = array(task.cube.pose.p).reshape(-1, 3)[0].copy()
        carry_reference = held_tcp[:3, :3].T @ (held_cube - held_tcp[:3, 3])
        report["held_cube_offset_in_tcp_m"] = carry_reference.tolist()
        carry_pose = held_tcp.copy()
        carry_pose[:2, 3] += destination[:2] - held_cube[:2]
        release_pose = carry_pose.copy()
        # Release 3 mm above the expected resting height; settling is verified.
        release_pose[:3, 3] = destination + [0, 0, 0.003] - held_tcp[:3, :3] @ carry_reference
        if release_pose[2, 3] < cube_z + 0.01:
            raise RuntimeError("Measured grasp would require going below the validated TCP floor.")
        retreat_pose = release_pose.copy()
        retreat_pose[2, 3] += 0.12

        stage("preflight placement IK")
        paths = [translation_waypoints(held_tcp, carry_pose),
                 translation_waypoints(carry_pose, release_pose),
                 translation_waypoints(release_pose, retreat_pose)]
        seed = qpos()[arm_ids]
        torso = transform(agent.torso_lift_link.pose)
        largest_jump = 0.0
        joint_paths = []
        for path in paths:
            joint_path = []
            for pose in path:
                next_q = model.solve(pose, seed, torso)
                jump = float(np.max(np.abs(next_q - seed)))
                largest_jump = max(largest_jump, jump)
                if jump > 0.35:
                    raise RuntimeError("Placement IK switches branches; stopping before transport.")
                seed = next_q
                joint_path.append(next_q.copy())
            joint_paths.append(joint_path)
        report["placement_kinematic_preflight"] = {
            "passed": True, "waypoints": sum(map(len, paths)),
            "max_joint_waypoint_change_rad": largest_jump, "collision_checked": False}

        if args.check_transport:
            stage("initialize transport collision planner")
            if version("mplib") != "0.1.1":
                raise RuntimeError("This adapter was tested with mplib 0.1.1; preserve the working environment.")
            cube_in_tcp = np.linalg.inv(transform(agent.tcp.pose)) @ transform(task.cube.pose)
            frozen_urdf, frozen_srdf, exclusions = frozen_fetch_urdf(
                agent.urdf_path, args.output_dir / "fetch_transport_model.urdf",
                dict(zip(names, qpos())), cube_in_tcp, report["object_full_dimensions_m"])
            # This diagnostic is restricted to PickCube's table + cube scene.
            # Ground is intentionally omitted because Fetch rests on it.
            table_mesh = task.table_scene.table.get_first_collision_mesh(to_world_frame=True)
            if table_mesh is None:
                raise RuntimeError("Table collision mesh was not available; no unchecked fallback.")
            environment_meshes = [("table", table_mesh.vertices, table_mesh.faces)]
            collision_log = {"scope": ["transport", "lower for placement"],
                             "excluded_environment_objects": ["ground (robot support)"],
                             "self_collision_exclusion_count": exclusions,
                             "joint_sample_spacing_rad": 0.01,
                             "held_object": "cube", "all_requested_segments_validated": False}
            report["collision_planning"] = collision_log
            transport_planner = TransportPlanner(frozen_urdf, frozen_srdf,
                transform(agent.robot.pose), dict(zip(names, qpos())), transform(agent.tcp.pose),
                environment_meshes, float(task.control_timestep), collision_log,
                environment_boxes=[obstacle_config] if obstacle is not None else [])
            report["collision_aware_planner"] = True
            print("Collision planner ready: Fetch + held cube vs " + ", ".join(collision_log["environment_objects"]) + "; transport/lowering only.", flush=True)

        if obstacle is not None:
            stage("preflight obstacle test")
            start_collisions = transport_planner.check(qpos()[arm_ids])
            carry_collisions = transport_planner.check(joint_paths[0][-1])
            release_collisions = transport_planner.check(joint_paths[1][-1])
            report["obstacle_preflight"] = dict(start=start_collisions,
                carry_goal=carry_collisions, release_goal=release_collisions)
            if start_collisions:
                raise RuntimeError("Test setup invalid: initial held-object state is in collision.")
            if args.scenario == "blocked-destination":
                # Only a collision of the carried cube with THIS obstacle counts
                # as the expected rejection. Other planner/IK errors are failures.
                expected = any("test_obstacle" in (c["link_name1"], c["link_name2"])
                               for c in release_collisions)
                # MPLib may report only the first colliding robot link. Verify
                # cube/obstacle volume overlap separately, including containment.
                from mplib.pymp.collision_detection import fcl
                cube_goal = pose_vector(release_pose @ cube_in_tcp)
                cube_box = fcl.CollisionObject(fcl.Box(report["object_full_dimensions_m"]),
                                               cube_goal[:3], cube_goal[3:])
                block_box = fcl.CollisionObject(fcl.Box(obstacle_config["full_size_m"]),
                                                np.asarray(obstacle_config["center_m"]))
                cube_blocked = bool(fcl.collide(cube_box, block_box, fcl.CollisionRequest()).is_collision())
                report["obstacle_preflight"]["cube_goal_volume_blocked"] = cube_blocked
                expected = expected and cube_blocked
                if not expected:
                    raise RuntimeError("Test setup invalid: destination did not block the carried cube.")
                report["test_passed"] = True
                report["test_outcome"] = "expected_destination_rejection"
                report["feasibility_status"] = "rejected_candidate_goal_collision"
                print("TEST PASS: blocked destination rejected before transport; cube remains held.", flush=True)
                return
            if carry_collisions or release_collisions:
                raise RuntimeError("Test setup invalid: detour requires clear carry and release goals.")
            # Plan to the far side in one request. Small Cartesian waypoints
            # inside the obstacle would be invalid goals and prevent a detour.
            start_arm = qpos()[arm_ids]
            direct_hit = transport_planner.first_collision([start_arm, joint_paths[0][-1]])
            report["obstacle_preflight"]["direct_transport_collision"] = direct_hit
            if direct_hit is None or not any("test_obstacle" in
                    (c["link_name1"], c["link_name2"]) for c in direct_hit["pairs"]):
                raise RuntimeError("Test setup invalid: direct transport does not hit the test obstacle.")

        stage("transport")
        if obstacle is not None:
            move_joints(joint_paths[0][-1], carry_pose)
        else:
            for pose in paths[0]:
                reach(pose)
        stage("lower for placement")
        for pose in paths[1]:
            reach(pose)

        if transport_planner is not None:
            report["collision_planning"]["all_requested_segments_validated"] = True
            count = len(report["collision_planning"]["segments"])
            print(f"PASS: {count} transport/lowering segments collision-validated before execution.", flush=True)
            transport_planner = None  # Opening/release and retreat are outside this phase's model.
        stage("release")
        carry_reference = None
        gripper = 1.0
        hold = qpos()[arm_ids]
        for _ in range(30):
            step(hold)
        if bool(array(agent.is_grasping(task.cube)).any()):
            raise RuntimeError("Cube still grasped after opening; stopping before retreat.")
        if not bool((qpos()[finger_ids] >= 0.035).all()):
            raise RuntimeError("Fingers did not open sufficiently for retreat.")

        stage("retreat")
        for pose in paths[2]:
            reach(pose)

        stage("verify placement")
        hold = qpos()[arm_ids]
        samples = []
        for _ in range(60):
            step(hold)
            samples.append(placement_check(
                array(task.cube.pose.p).reshape(-1, 3)[0], destination,
                array(task.cube.get_linear_velocity()).reshape(-1, 3)[0],
                array(task.cube.get_angular_velocity()).reshape(-1, 3)[0],
                bool(array(agent.is_grasping(task.cube)).any()),
                array(agent.tcp.pose.p).reshape(-1, 3)[0],
                bool((qpos()[finger_ids] >= 0.035).all())))
        report["placement_samples"] = samples[-10:]
        report["success"] = bool(all(sample["passed"] for sample in samples[-10:]))
        if not report["success"]:
            raise RuntimeError("Placement did not pass release, position, height, and settling checks.")
        print("PASS: cube relocated, released, and settled; gripper retreated.")
        if args.scenario == "blocked-transport":
            detours = [item for item in report["collision_planning"]["segments"]
                       if item["stage"] == "transport" and item["method"] == "RRTConnect"
                       and item["status"] == "validated"]
            report["test_passed"] = bool(detours) and not report["obstacle_contact"]["detected"]
            report["test_outcome"] = "detour_and_placement_passed" if report["test_passed"] else "detour_not_demonstrated"
            if not report["test_passed"]:
                raise RuntimeError("Placement completed but the requested detour test was not demonstrated.")
            print("TEST PASS: blocked direct path, validated detour, and successful placement.", flush=True)
        else:
            report["test_outcome"] = "baseline_placement_passed"
    except Exception as error:
        report["error"] = str(error)
        if args.scenario != "baseline":
            report["test_passed"] = False
            if report["test_outcome"] == "not_completed":
                report["test_outcome"] = "stopped_without_test_pass"
        report["failure_stage"] = report["stage"]
        print(f"STOP at {report['stage']}: {error}", flush=True)
        raise
    finally:
        report["steps"] = steps
        report["elapsed_wall_seconds"] = time.perf_counter() - started
        report["video_frame_count"] = len(frames)
        if env is not None:
            try:
                agent, task = env.unwrapped.agent, env.unwrapped
                report["simulation_seconds"] = steps * float(task.control_timestep)
                report["final_object_state"] = {
                    "object_id": "cube", "pose_wxyz": array(task.cube.pose.raw_pose).reshape(-1).tolist(),
                    "linear_velocity": array(task.cube.get_linear_velocity()).reshape(-1).tolist(),
                    "angular_velocity": array(task.cube.get_angular_velocity()).reshape(-1).tolist()}
                report["final_robot_state"] = {
                    "joint_names": [j.name for j in agent.robot.get_active_joints()],
                    "qpos": array(agent.robot.get_qpos()).reshape(-1).tolist(),
                    "root_pose_wxyz": array(agent.robot.pose.raw_pose).reshape(-1).tolist()}
            except Exception as state_error:
                report["state_capture_error"] = str(state_error)
            try:
                env.close()
            except Exception as close_error:
                report["close_error"] = str(close_error)
        (args.output_dir / "result.json").write_text(json.dumps(report, indent=2))
        if frames:
            try:
                import imageio.v2 as imageio
                imageio.mimsave(args.output_dir / "execution.gif", frames, duration=100, loop=0)
            except Exception as video_error:
                report["video_error"] = str(video_error)
                (args.output_dir / "result.json").write_text(json.dumps(report, indent=2))
        print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()