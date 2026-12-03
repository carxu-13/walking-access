"""Build the shared walking-room pilot. Run --help for the three reset layouts."""
import argparse
from copy import deepcopy
from datetime import datetime
from collections import deque
import json
import math
from pathlib import Path


def box(name, x, y, dims, color, z=None):
    return dict(id=name, center_m=[x, y, dims[2]/2 if z is None else z],
                size_m=list(dims), yaw_rad=0, color=color)


def make_layout(case):
    candidates = {"side_storage": [1.3, 1.9], "north_lane": [2.65, 3.4]}
    start = [2.65, .55]
    xy = {"initial": start, "side-storage": candidates["side_storage"],
          "north-lane": candidates["north_lane"]}[case]
    walls = [box("east_wall", 4.05, 2, (.1, 4.2, .15), "wall"),
             box("south_wall", 2, -.05, (4, .1, .15), "wall"),
             box("north_wall", 2, 4.05, (4, .1, .15), "wall"),
             box("west_south", -.05, .75, (.1, 1.5, .15), "wall"),
             box("west_north", -.05, 3.25, (.1, 1.5, .15), "wall")]
    return dict(scene_id="bedroom_pilot_01", layout=case, units="m",
                coordinate_frame="world: +z up; dimensions are full lengths",
                bounds_xy_m=[[0, 0], [4, 4]], grid_m=.05, walking_width_m=.70,
                fixed=[box("bed", 3, 1.95, (2, 1.7, .50), "bed"), *walls],
                movable=[box("cube", *xy, (.04,.04,.04), "cube")],
                robot=dict(id="fetch", root_xyz_m=[.65,3.45,0],
                           yaw_rad=0, footprint_size_m=[.75,.75],
                           footprint_model="assumed parked-base box; pilot geometry only"),
                candidates_xy_m=candidates,
                routes={"requested": {"id":"bedside_to_door","start_xy_m":[3.5,.55],"goal_xy_m":[.40,2.]},
                        "protected": {"id":"north_side_to_door","start_xy_m":[3.5,3.4],"goal_xy_m":[.40,2.]}})


def route_exists(scene, route):
    # Independent smoke check for the fixture: circle of radius width/2,
    # four-neighbour search, plus half-cell diagonal for conservative sampling.
    step = scene["grid_m"]
    radius = scene["walking_width_m"]/2 + step/math.sqrt(2)
    robot = scene["robot"]
    rects = [(o["center_m"][:2], o["size_m"][:2]) for o in scene["fixed"] + scene["movable"]]
    rects.append((robot["root_xyz_m"][:2], robot["footprint_size_m"]))
    def free(node):
        x, y = [i*step for i in node]
        if min(x, y, 4-x, 4-y) < radius:
            return False
        for (cx, cy), (sx, sy) in rects:
            if math.hypot(max(abs(x-cx)-sx/2,0), max(abs(y-cy)-sy/2,0)) <= radius:
                return False
        return True
    def node(xy):
        return tuple(round(v/step) for v in xy)
    start, goal = node(route["start_xy_m"]), node(route["goal_xy_m"])
    if not free(start) or not free(goal):
        return False
    seen, pending = {start}, deque([start])
    while pending:
        x, y = pending.popleft()
        if (x,y) == goal:
            return True
        for nxt in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if nxt not in seen and free(nxt):
                seen.add(nxt)
                pending.append(nxt)
    return False


def finger_vertices(urdf, links):
    """Fetch collision-mesh vertices in each finger link's local frame."""
    import xml.etree.ElementTree as ET
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    source = Path(urdf).resolve()
    root = ET.parse(source).getroot()
    vertices = {}
    for link in links:
        parts = []
        for collision in root.findall(f"./link[@name='{link.name}']/collision"):
            mesh = collision.find("geometry/mesh")
            path = source.parent / mesh.get("filename").removeprefix("package://")
            points = np.asarray(trimesh.load(str(path), force="mesh").vertices)
            points = points * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = collision.find("origin")
            if origin is not None:
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                points = Rotation.from_euler("xyz", rpy).apply(points) + xyz
            parts.append(points)
        if parts:
            vertices[link.name] = np.vstack(parts)
    return vertices


def read_destination(plan_path, scene):
    from walking_access.planning.accessibility import overlapping, object_rect, rect, room_rect
    from walking_access.planning.scene_adapter import validate_scene
    validate_scene(scene)
    plan = json.loads(plan_path.read_text())
    actions = plan.get("actions", [])
    if plan.get("status") != "success" or len(actions) != 1 or actions[0]["object_id"] != "cube":
        raise ValueError("Expected a successful single-action cube relocation plan")
    xy = actions[0]["destination_xy_m"]
    if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
        raise ValueError("Expected two finite destination coordinates in meters")
    cube, = scene["movable"]
    if cube["id"] != "cube":
        raise ValueError("This pilot supports one movable cube")
    bounds = rect(xy, cube["size_m"][:2])
    x0,y0,x1,y1 = room_rect(scene)
    if (bounds[0] < x0 or bounds[1] < y0 or bounds[2] > x1 or bounds[3] > y1
        or any(overlapping(bounds, object_rect(o)) for o in scene["fixed"])):
        raise ValueError("Destination footprint outside the room or overlapping furniture")
    return xy


def route_summary(scene):
    from walking_access.planning.accessibility import check_routes
    return {name: {"accessible": entry["accessible"], "reason": entry["reason"]}
            for name, entry in check_routes(scene)["routes"].items()}


def continuous_waypoint(model, target, seed, torso):
    """Prefer the previous posture while enforcing the waypoint jump budget."""
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def residual(q):
        actual = model.fk(q, torso)
        angle = Rotation.from_matrix(target[:3,:3].T @ actual[:3,:3]).as_rotvec()
        return np.r_[actual[:3,3] - target[:3,3], .3 * angle, .001 * (q-seed)]

    lower = np.maximum(model.lower, seed - .35)
    upper = np.minimum(model.upper, seed + .35)
    q = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper),
                      max_nfev=120).x
    err = residual(q)
    distance = float(np.linalg.norm(err[:3]))
    angle = float(np.linalg.norm(err[3:6]) / .3)
    return q, distance, angle


def placement_path(model, start, end, seed, torso, label, diagnostics):
    import numpy as np
    from walking_access.simulation.fetch_executor import translation_waypoints

    path = []
    def advance(previous, target, depth):
        nonlocal seed
        q, distance, angle = continuous_waypoint(model, target, seed, torso)
        jump = float(np.max(abs(q-seed)))
        if distance < .001 and angle < .01 and jump <= .35 + 1e-12:
            diagnostics["max_joint_step_rad"] = max(diagnostics["max_joint_step_rad"], jump)
            path.append((target, q))
            seed = q
            return
        if depth < 3:
            mid = previous.copy()
            mid[:3,3] = (previous[:3,3] + target[:3,3]) / 2
            advance(previous, mid, depth+1)
            advance(mid, target, depth+1)
            return
        diagnostics["failure"] = dict(phase=label, waypoint_xyz_m=target[:3,3].tolist(),
            previous_joints_rad=seed.tolist(), position_error_m=distance,
            rotation_error_rad=angle, joint_step_rad=jump)
        raise RuntimeError(f"Placement IK failed during {label} at {target[:3,3]}: "
                           f"{distance*1000:.2f} mm, {angle:.4f} rad")

    previous = start
    for target in translation_waypoints(start, end):
        advance(previous, target, 0)
        previous = target
    return path


def choose_retreat(scene, base_pose, link_boxes):
    """Sample a straight backward sweep and require clearance at the endpoint."""
    import numpy as np
    heading = base_pose[:2,0]
    if abs(base_pose[2,0]) > .01:
        raise RuntimeError("Retreat requires a level base")
    origin = base_pose[:2,3]
    obstacles = []
    for obj in scene["fixed"] + scene["movable"]:
        center, half = np.array(obj["center_m"]), np.array(obj["size_m"])/2
        obstacles.append((center-half, center+half))
    candidate = deepcopy(scene)
    candidate["robot"]["footprint_size_m"] = [v+.04 for v in scene["robot"]["footprint_size_m"]]
    for distance in np.arange(0., 2.01, .01):
        delta = np.r_[-distance*heading, 0.]
        for lower, upper in link_boxes:
            if any(np.all(upper+delta > lo) and np.all(lower+delta < hi)
                   for lo, hi in obstacles):
                raise RuntimeError("Straight retreat sweep intersects scene geometry")
        candidate["robot"]["root_xyz_m"][:2] = (origin-distance*heading).tolist()
        # Stay within the room with the declared base footprint.
        half = np.array(candidate["robot"]["footprint_size_m"])/2
        xy = np.array(candidate["robot"]["root_xyz_m"][:2])
        if np.any(xy-half < scene["bounds_xy_m"][0]) or np.any(xy+half > scene["bounds_xy_m"][1]):
            break
        if distance >= .10 and all(v["accessible"] for v in route_summary(candidate).values()):
            return xy
    raise RuntimeError("No route-clearing position found along a straight backward retreat")


def configure_working_stance(scene, destination_xy, check_retreat=False):
    """Fit the nearby reset stance inside the room and check base geometry."""
    import numpy as np
    from walking_access.planning.accessibility import overlapping, object_rect, robot_rect
    x, y = scene["movable"][0]["center_m"][:2]
    proposed = np.array([(x+destination_xy[0])/2-.50, (y+destination_xy[1])/2])
    half = np.array(scene["robot"]["footprint_size_m"])/2
    # 2 cm matches the retreat search inflation; 1.5 cm allows tracking error.
    margin = .035
    lower = np.array(scene["bounds_xy_m"][0]) + half + margin
    upper = np.array(scene["bounds_xy_m"][1]) - half - margin
    if np.any(lower > upper):
        raise ValueError("Room is too small for the declared Fetch footprint")
    center = np.clip(proposed, lower, upper)
    offsets = [(dx, dy) for dx in (0., -.05, .05, -.10, .10, -.15, .15)
               for dy in np.arange(-.35, .351, .025)]
    import os

    preferred_dx = 0.05 if os.environ.get("FETCH_TEST_FORWARD_STANCE") == "1" else 0.0
    preferred_dy = -0.05 if os.environ.get("FETCH_TEST_SOUTH_STANCE") == "1" else 0.0

    offsets.sort(key=lambda d: (
        round((d[0] - preferred_dx)**2 + (d[1] - preferred_dy)**2, 10),
        abs(d[0]),
        d[1],
    ))
    rejected = []
    for dx, dy in offsets:
        stance = center + [dx, dy]
        if np.any(stance < lower-1e-9) or np.any(stance > upper+1e-9):
            continue
        candidate = deepcopy(scene)
        candidate["robot"]["root_xyz_m"] = [*stance.tolist(), 0.]
        candidate["robot"]["yaw_rad"] = 0.
        bounds = robot_rect(candidate)
        padded = (bounds[0]-margin, bounds[1]-margin,
                  bounds[2]+margin, bounds[3]+margin)
        if any(overlapping(padded, object_rect(obj))
               for obj in candidate["fixed"] + candidate["movable"]):
            rejected.append("footprint_overlap")
            continue
        diagnostic = dict(proposed_xy_m=proposed.tolist(), selected_xy_m=stance.tolist(),
                          boundary_margin_m=margin, scope="base footprint geometry",
                          rejected_stances=len(rejected))
        if check_retreat:
            after = deepcopy(candidate)
            after["movable"][0]["center_m"][:2] = list(destination_xy)
            pose = np.eye(4)
            pose[:2,3] = stance
            for obj in after["fixed"] + after["movable"]:
                obj["center_m"][2] = .5
                obj["size_m"][2] = 1.
            box = (np.r_[stance-half, 0.], np.r_[stance+half, 1.])
            try:
                goal = choose_retreat(after, pose, [box])
            except RuntimeError as exc:
                rejected.append(str(exc))
                continue
            diagnostic["predicted_retreat_xy_m"] = goal.tolist()
        scene["robot"] = candidate["robot"]
        scene["working_stance_preflight"] = diagnostic
        return diagnostic
    raise ValueError("No nearby stance passed footprint and retreat checks; "
                     f"tested {len(rejected)} valid-boundary candidates")


def hold_manipulation_base(agent):
    """Force-limited simulated planar position hold; NOT a real-wheel brake model.

    The stock base controller only writes velocity targets. Its zero command
    damps motion but does not restore position after arm reaction forces.
    Restore controller.set_drive_property() before commanding base travel.
    """
    import numpy as np

    controller = agent.controller.controllers["base"]
    expected = ["root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint"]
    if [j.name for j in controller.joints] != expected:
        raise RuntimeError("Unexpected base joints for manipulation position hold")
    names = [j.name for j in agent.robot.get_active_joints()]
    qpos = agent.robot.get_qpos()
    limits = np.broadcast_to(controller.config.force_limit, 3)
    stiffness, damping = 1e5, 5e3
    try:
        for i, joint in enumerate(controller.joints):
            # Joint coordinates differ from the base's world pose.
            joint.set_drive_target(qpos[..., names.index(joint.name)])
            mode = controller.config.drive_mode
            if not isinstance(mode, str):
                mode = mode[i]
            joint.set_drive_properties(stiffness, damping,
                                       force_limit=float(limits[i]), mode=mode)
    except Exception:
        controller.set_drive_property()
        raise
    return dict(model="force-limited simulated planar position hold",
                stiffness=stiffness, damping=damping,
                force_limits=limits.astype(float).tolist(),
                active=True, released_for_retreat=False,
                max_xy_drift_m=0., max_yaw_drift_rad=0.)


def floor_grasp_trial(env, output, layout=None, destination_xy=None, record=None, base_retreat=False, active_id="cube", intermediate=False, command_guard=None):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from walking_access.simulation.fetch_executor import ARM_NAMES, ArmModel, array, transform

    task = env.unwrapped
    agent, cube = task.agent, task.objects[active_id]
    names = [joint.name for joint in agent.robot.get_active_joints()]
    arm = [names.index(n) for n in ARM_NAMES]
    body = [names.index(n) for n in agent.body_joint_names]
    torso = names.index("torso_lift_joint")
    def joints():
        return array(agent.robot.get_qpos()).reshape(-1)
    def cube_xyz():
        return array(cube.pose.p).reshape(3).copy()

    initial = joints().copy()
    body_goal = initial[body].copy()
    torso_slot = body.index(torso)
    base = transform(agent.base_link.pose)
    report = {"success": False, "stage": "setup", "steps": 0,
              "base_xyz_m": base[:3, 3].tolist(), "required_rise_m": .08}
    placing = destination_xy is not None
    if placing:
        report.update(placement_success=False, destination_xy_m=destination_xy,
                      working_stance_preflight=layout.get("working_stance_preflight"),
                      motion_check="waypoint IK and runtime grasp/floor guards",
                      routes_before_at_working_base=route_summary(layout))
    grip = 1.
    model = ArmModel(agent.urdf_arm_ik_path)

    fingers = (agent.finger1_link, agent.finger2_link)
    geometry = finger_vertices(agent.urdf_path, fingers)
    # With the commanded top-down rotation, local +X points down.
    tip_extension = max(float(v[:, 0].max()) for v in geometry.values())
    tip_clearance = .012  # Above the room floor surface (world z = 0).
    target_z = None
    report["tip_extension_m"] = tip_extension

    def step(q, base_speed=0.):
        if report.get("base_hold", {}).get("active") and base_speed != 0.:
            raise RuntimeError("Release manipulation base hold before driving")
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        action[..., :7] = q
        action[..., 7] = grip
        action[..., 11] = base_speed
        action[..., 8:11] = np.clip((body_goal - joints()[body]) / .1, -.1, .1)
        if command_guard is not None and base_speed == 0.:
            command_guard(report["stage"], q)
        _, _, _, truncated, _ = env.step(action)
        report["steps"] += 1
        if record and report["steps"] % 6 == 0:
            record(report["stage"])
        if array(truncated).any():
            raise RuntimeError("Episode time limit reached")
        now = transform(agent.base_link.pose)
        if report.get("base_hold", {}).get("active"):
            hold_info = report["base_hold"]
            hold_info["max_xy_drift_m"] = max(hold_info["max_xy_drift_m"],
                float(np.linalg.norm(now[:2,3]-base[:2,3])))
            delta_yaw = math.atan2(now[1,0], now[0,0])-math.atan2(base[1,0], base[0,0])
            hold_info["max_yaw_drift_rad"] = max(hold_info["max_yaw_drift_rad"],
                abs(math.atan2(math.sin(delta_yaw), math.cos(delta_yaw))))
        if report["stage"] != "base retreat" and np.linalg.norm(now[:2, 3] - base[:2, 3]) > .01:
            raise RuntimeError("Base moved more than 1 cm")
        heights = {}
        for finger in fingers:
            matrix = transform(finger.pose)
            heights[finger.name] = float((geometry[finger.name] @ matrix[2,:3]).min() + matrix[2,3])
        forces = {}
        for link in (agent.tcp, *fingers):
            f = task.scene.get_pairwise_contact_forces(link, task.objects["floor"])
            forces[link.name] = float(np.linalg.norm(array(f)))
        report["last_sample"] = dict(step=report["steps"], stage=report["stage"],
            target_tcp_z_m=target_z, actual_tcp_z_m=float(transform(agent.tcp.pose)[2,3]),
            finger_mesh_min_z_m=heights, floor_contact_force_n=forces)
        if max(forces.values()) > 1.0:
            name = max(forces, key=forces.get)
            raise RuntimeError(f"{name} floor contact {forces[name]:.2f} N; see last_sample in report")
        if report["stage"] in ("descend","close","lift","lower","release","retreat") and min(heights.values()) < .002:
            raise RuntimeError("Finger mesh came within 2 mm of floor; see last_sample in report")

        if report["stage"] in ("transport", "lower"):
            if not bool(array(agent.is_grasping(cube)).all()):
                raise RuntimeError("Lost grasp during " + report["stage"])
            tcp = transform(agent.tcp.pose)
            if np.linalg.norm(cube_xyz() - (tcp[:3,3] + tcp[:3,:3] @ offset)) > .02:
                raise RuntimeError("Cube slipped more than 2 cm")

    def reach(pose, restarts=False, command=None):
        nonlocal target_z
        target_z = float(pose[2,3])
        start = joints()[arm].copy()
        q = model.solve(pose, start, transform(agent.torso_lift_link.pose), restarts) if command is None else command
        count = max(8, math.ceil(1.5 * max(abs(q-start))/.02))
        for t in np.linspace(0, 1, count+1)[1:]:
            step(start + t*t*(3-2*t)*(q-start))
        tolerance = .003 if report["stage"] in ("descend", "lower") else .008
        for attempt in range(3):
            stable = 0
            for _ in range(80):
                step(q)
                actual = transform(agent.tcp.pose)
                distance = np.linalg.norm(actual[:3, 3]-pose[:3, 3])
                angle = Rotation.from_matrix(actual[:3,:3].T @ pose[:3,:3]).magnitude()
                stable = stable+1 if distance <= tolerance and angle <= .05 else 0
                if stable >= 5:
                    return
            torso_now = transform(agent.torso_lift_link.pose)
            current = joints()[arm].copy()
            contacts = {}
            for link in agent.robot.get_links():
                for obj in task.objects:
                    if obj in ("floor", active_id):
                        continue
                    force = float(np.linalg.norm(array(
                        task.scene.get_pairwise_contact_forces(link, task.objects[obj]))))
                    if force > 1.:
                        contacts[f"{link.name}/{obj}"] = force
            diagnostic = dict(stage=report["stage"], attempt=attempt,
                target_xyz_m=pose[:3,3].tolist(), actual_xyz_m=actual[:3,3].tolist(),
                position_error_m=float(distance), orientation_error_rad=float(angle),
                max_joint_error_rad=float(np.max(abs(current-q))),
                model_actual_error_m=float(np.linalg.norm(
                    model.fk(current, torso_now)[:3,3]-actual[:3,3])),
                commanded_fk_error_m=float(np.linalg.norm(
                    model.fk(q, torso_now)[:3,3]-pose[:3,3])),
                torso_xyz_m=torso_now[:3,3].tolist(), furniture_contacts_n=contacts)
            report.setdefault("tracking_recovery", []).append(diagnostic)
            if contacts:
                raise RuntimeError("Tracking stalled with furniture contact; see tracking_recovery")
            if command is None or attempt == 2:
                break
            corrected, ik_distance, ik_angle = continuous_waypoint(model, pose, current, torso_now)
            correction = float(np.max(abs(corrected-current)))
            diagnostic.update(correction_rad=correction, corrected_ik_error_m=ik_distance)
            if ik_distance >= .001 or ik_angle >= .01 or correction > .05:
                raise RuntimeError("Tracking correction exceeded bounds; see tracking_recovery")
            print(f"Refreshing waypoint IK from measured torso pose: {distance*1000:.1f} mm error",
                  flush=True)
            for fraction in np.linspace(0., 1., 9)[1:]:
                step(current + fraction*(corrected-current))
            q = corrected
        raise RuntimeError(f"TCP tracking error {distance*1000:.1f} mm, {angle:.3f} rad; "
                           "see tracking_recovery in relocation_result.json")

    def stage(name):
        report["stage"] = name
        print("Floor pilot:", name, flush=True)

    try:
        controllers = agent.controller.controllers
        if (list(controllers) != ["arm","gripper","body","base"] or
            env.action_space.shape[-1] != 13 or controllers["arm"].config.normalize_action or
            controllers["arm"].config.use_delta or [j.name for j in controllers["arm"].joints] != ARM_NAMES):
            raise RuntimeError("Expected Fetch pd_joint_pos controller")
        report["base_hold"] = hold_manipulation_base(agent)
        print("Base position hold enabled for manipulation (simulation PD drives)", flush=True)
        stage("lower torso with gripper open")
        for height in np.linspace(initial[torso], .005, 100):
            body_goal[torso_slot] = height
            step(initial[arm])
        for _ in range(50):
            step(initial[arm])
        report["torso_joint_m"] = float(joints()[torso])
        if abs(joints()[torso]-.005) > .01:
            raise RuntimeError("Torso did not reach low position")
        origin = cube_xyz()
        report["initial_cube_xyz_m"] = origin.tolist()
        target = np.eye(4)
        target[:3,:3] = Rotation.from_euler("y", math.pi/2).as_matrix()
        target[:3,3] = origin + [0,0,.16]
        stage("reach above cube")
        reach(target, True)
        stage("descend")
        grasp_z = tip_extension + tip_clearance
        report["grasp_tcp_z_m"] = grasp_z
        print(f"Grasp TCP z={grasp_z:.3f} m, nominal finger clearance={tip_clearance:.3f} m")
        start_z = float(target[2,3])
        count = max(1, math.ceil((start_z-grasp_z)/.005))
        for z in np.linspace(start_z, grasp_z, count+1)[1:]:
            target[2,3] = z
            reach(target)
        stage("close")
        grip = -1.
        hold = joints()[arm].copy()
        for _ in range(30):
            step(hold)
        if not bool(array(agent.is_grasping(cube)).all()):
            raise RuntimeError("Could not verify two-finger grasp")
        stage("lift")
        start_z = float(transform(agent.tcp.pose)[2,3])
        for rise in np.linspace(.0,.12,13)[1:]:
            target[2,3] = start_z + rise
            reach(target)
        stage("verify hold")
        hold = joints()[arm].copy()
        samples = []
        for _ in range(20):
            step(hold)
            samples.append(bool(array(agent.is_grasping(cube)).all()) and cube_xyz()[2]-origin[2] >= .08)
        report["cube_rise_m"] = float(cube_xyz()[2]-origin[2])
        if not all(samples[-10:]):
            raise RuntimeError("Could not verify sustained 8 cm cube lift")
        report["success"] = not placing
        print(f"PASS: held cube {report['cube_rise_m']*100:.1f} cm above start")
        if placing:
            from walking_access.simulation.fetch_executor import placement_check
            stage("preflight placement IK")
            tcp = transform(agent.tcp.pose)
            offset = tcp[:3,:3].T @ (cube_xyz() - tcp[:3,3])
            destination = np.array([*destination_xy, origin[2]])
            carry = tcp.copy()
            carry[:2,3] += destination[:2] - cube_xyz()[:2]
            release = carry.copy()
            release[:3,3] = destination + [0,0,.003] - tcp[:3,:3] @ offset
            retreat = release.copy()
            retreat[2,3] += .12
            paths = []
            seed = joints()[arm].copy()
            torso_pose = transform(agent.torso_lift_link.pose)
            diagnostics = {"max_joint_step_rad": 0.}
            report["placement_ik"] = diagnostics
            for label, start, end in (("transport", tcp, carry), ("lower", carry, release),
                                      ("retreat", release, retreat)):
                path = placement_path(model, start, end, seed, torso_pose, label, diagnostics)
                paths.append(path)
                seed = path[-1][1]
            from copy import deepcopy as copy_scene
            from walking_access.simulation.articulated_fetch import Screen, Rejected

            stage("check commanded transport and lowering path")

            # Start from the state Fetch actually reached after grasping.
            collision_scene = copy_scene(layout)
            object_poses = {
                obj["id"]: transform(task.objects[obj["id"]].pose)
                for obj in collision_scene["fixed"] + collision_scene["movable"]
            }
            for obj in collision_scene["movable"]:
                obj["center_m"] = object_poses[obj["id"]][:3, 3].tolist()

            cube_pose = object_poses[active_id]
            measured_joints = dict(zip(names, joints().tolist(), strict=True))
            checker = Screen(
                collision_scene,
                {"object_id": active_id, "destination_xy_m": list(destination_xy)},
                agent.urdf_path,
                measured_joints,
                transform(agent.robot.pose),
                cube_pose,
                [],
                object_poses,
            )

            # Keep the cube at its measured pose relative to the closed gripper.
            checker.offset = np.linalg.inv(transform(agent.tcp.pose)) @ cube_pose

            check = {
                "status": "checking",
                "scope": "commanded_transport_and_lowering_after_lift",
                "waypoints_checked": 0,
            }
            report["commanded_path_check"] = check

            try:
                check["phase"] = "start of transport"
                checker.sample("start of transport", allow_pads=True)

                for phase, waypoints in zip(("transport", "lower"), paths[:2]):
                    for index, (_, joint_target) in enumerate(waypoints):
                        check.update(phase=phase, waypoint_index=index)
                        arm_target = dict(zip(ARM_NAMES, joint_target, strict=True))
                        checker.segment(phase, arm_target, pads=True)
                        check["waypoints_checked"] += 1
            except Rejected as exc:
                check.update(status="rejected", reason=str(exc))
                raise RuntimeError(
                    f"Commanded path rejected before transport: {exc}"
                ) from exc

            check["status"] = "passed" 
            for label, path in zip(("transport", "lower"), paths[:2]):
                stage(label)
                for pose, q in path:
                    reach(pose, command=q)
            stage("release")
            grip = 1.
            hold = joints()[arm].copy()
            for _ in range(30):
                step(hold)
            finger_ids = [names.index(n) for n in agent.gripper_joint_names]
            if bool(array(agent.is_grasping(cube)).any()) or min(joints()[finger_ids]) < .035:
                raise RuntimeError("Release failed before retreat")
            stage("retreat")
            for pose, q in paths[2]:
                reach(pose, command=q)
            stage("verify placement")
            hold = joints()[arm].copy()
            samples = []
            for _ in range(60):
                step(hold)
                samples.append(placement_check(cube_xyz(), destination,
                    array(cube.get_linear_velocity()).reshape(3),
                    array(cube.get_angular_velocity()).reshape(3),
                    bool(array(agent.is_grasping(cube)).any()),
                    transform(agent.tcp.pose)[:3,3], min(joints()[finger_ids]) >= .035))
            report["placement_samples"] = samples[-10:]
            report["placement_success"] = all(v["passed"] for v in samples[-10:])
            # The checker accepts axis-aligned boxes. Project the measured
            # cube and rotated base box onto world axes before rasterizing.
            final = deepcopy(layout)
            obj = final["movable"][0]
            cube_pose = transform(cube.pose)
            obj["center_m"] = cube_xyz().tolist()
            obj["size_m"] = (abs(cube_pose[:3,:3]) @ obj["size_m"]).tolist()
            base_pose = transform(agent.base_link.pose)
            robot = final["robot"]
            robot["root_xyz_m"] = base_pose[:3,3].tolist()
            yaw = math.atan2(base_pose[1,0], base_pose[0,0])
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            w,h = robot["footprint_size_m"]
            robot.update(yaw_rad=0, measured_yaw_rad=yaw,
                         footprint_size_m=[c*w+s*h,s*w+c*h])
            report["routes_before_base_retreat"] = route_summary(final)
            if base_retreat:
                if not report["placement_success"]:
                    raise RuntimeError("Placement verification failed before base retreat")
                stage("base retreat")
                links = agent.robot.get_links()
                geometry_all = finger_vertices(agent.urdf_path, links)
                boxes = []
                for link in links:
                    if link.name in geometry_all:
                        pose = transform(link.pose)
                        points = geometry_all[link.name] @ pose[:3,:3].T + pose[:3,3]
                        boxes.append((points.min(axis=0), points.max(axis=0)))
                target_xy = choose_retreat(final, base_pose, boxes)
                report["base_retreat"] = dict(target_xy_m=target_xy.tolist(),
                    check="sampled translated collision-mesh AABBs and runtime contacts",
                    passed=False)
                heading = base_pose[:2,0].copy()
                start_xy = base_pose[:2,3].copy()
                length = float(np.linalg.norm(target_xy-start_xy))
                previous_progress = 0.
                hold = joints()[arm].copy()
                controllers["base"].set_drive_property()
                report["base_hold"].update(active=False, released_for_retreat=True)
                print("Base position hold released; restoring velocity control for retreat", flush=True)
                try:
                    for index in range(1600):
                        actual = transform(agent.base_link.pose)
                        progress = float((start_xy-actual[:2,3]) @ heading)
                        lateral = actual[:2,3] - start_xy + progress*heading
                        yaw_error = math.atan2(actual[1,0], actual[0,0]) - yaw
                        if np.linalg.norm(lateral) > .015 or abs(yaw_error) > .03:
                            raise RuntimeError("Base drift exceeded retreat tolerance")
                        remaining = length-progress
                        if abs(remaining) < .005:
                            break
                        step(hold, float(np.clip(-1.5*remaining, -.08, .03)))
                        for link in links:
                            for name in [o["id"] for o in layout["fixed"]+layout["movable"]]:
                                force = task.scene.get_pairwise_contact_forces(link, task.objects[name])
                                if np.linalg.norm(array(force)) > 1.:
                                    raise RuntimeError(f"Retreat contact between {link.name} and {name}")
                        if (index+1) % 100 == 0:
                            print(f"Base retreat: {progress:.3f} / {length:.3f} m", flush=True)
                            if progress-previous_progress < .005:
                                report["base_retreat"]["stall_diagnostics"] = {
                                    "base_pose_xyz_m": actual[:3,3].tolist(),
                                    "root_joint_positions": joints()[:3].tolist(),
                                    "root_joint_velocities": array(agent.robot.get_qvel()).reshape(-1)[:3].tolist(),
                                    "commanded_forward_speed": float(np.clip(-1.5*remaining, -.08, .03)),
                                    "floor_contact_force_n": {
                                        link.name: float(np.linalg.norm(array(
                                            task.scene.get_pairwise_contact_forces(link, task.objects["floor"]))))
                                        for link in (agent.base_link, agent.l_wheel_link, agent.r_wheel_link)
                                    },
                                }
                                raise RuntimeError("Base retreat stalled; see base_retreat.stall_diagnostics")
                            previous_progress = progress
                    else:
                        raise RuntimeError("Base retreat exceeded step budget")
                finally:
                    for _ in range(10):
                        step(hold)
                actual = transform(agent.base_link.pose)
                report["base_retreat"]["final_xy_m"] = actual[:2,3].tolist()
                report["base_retreat"]["passed"] = bool(np.linalg.norm(actual[:2,3]-target_xy) < .015)
                robot["root_xyz_m"] = actual[:3,3].tolist()
                actual_yaw = math.atan2(actual[1,0],actual[0,0])
                c,s = abs(math.cos(actual_yaw)),abs(math.sin(actual_yaw))
                robot.update(measured_yaw_rad=actual_yaw, footprint_size_m=[c*w+s*h,s*w+c*h])
                obj["center_m"] = cube_xyz().tolist()
                obj["size_m"] = (abs(transform(cube.pose)[:3,:3]) @ layout["movable"][0]["size_m"]).tolist()
                if np.linalg.norm(cube_xyz()[:2]-destination[:2]) > .02:
                    raise RuntimeError("Cube displaced during base retreat")
            (output/"measured_scene.json").write_text(json.dumps(final, indent=2))
            report["routes_after"] = route_summary(final)
            parked = deepcopy(final)
            parked["robot"] = layout["planner_parked_robot"]
            report["hypothetical_routes_if_reparked"] = route_summary(parked)
            report["success"] = report["placement_success"] and (not base_retreat or report["base_retreat"]["passed"]) and all(
                report["routes_after"][name]["accessible"] for name in report["routes_after"] if not intermediate or name != "requested")
            print("Placement passed:", report["placement_success"], flush=True)
            print("Measured routes:", report["routes_after"], flush=True)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["final_base_xyz_m"] = transform(agent.base_link.pose)[:3,3].tolist()
        report["final_cube_xyz_m"] = cube_xyz().tolist()
        if report.get("base_hold", {}).get("active"):
            try:
                agent.controller.controllers["base"].set_drive_property()
                report["base_hold"]["active"] = False
            except Exception as exc:
                report["base_hold"]["cleanup_error"] = str(exc)
        (output/("relocation_result.json" if placing else "floor_grasp_result.json")).write_text(json.dumps(report, indent=2))


def render_scene(layout, output, floor_grasp=False, destination_xy=None, gif=False, base_retreat=False, live_session=None):
    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    import sapien
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.registration import register_env

    colors = dict(bed=[.32,.53,.75,1], wall=[.55,.55,.55,1],
                  cube=[1,.1,.04,1], floor=[.85,.80,.7,1])

    @register_env("WalkingRoomPilot-v1", max_episode_steps=10000 if live_session else 5000)
    class WalkingRoom(BaseEnv):
        SUPPORTED_ROBOTS = ["fetch"]
        SUPPORTED_REWARD_MODES = ["none"]

        @property
        def _default_human_render_camera_configs(self):
            if gif and not base_retreat:
                x, y = layout["movable"][0]["center_m"][:2]
                pose = sapien_utils.look_at([x+.68, y-.95, .85], [x-.15, y-.06, .22])
                return CameraConfig("room_view", pose, 640, 480, .95, .01, 30)
            pose = sapien_utils.look_at([1.9,1.0,6.4],[2,2,0])
            return CameraConfig("room_view", pose, 800, 800, .85, .01, 30)

        def _load_agent(self, options):
            super()._load_agent(options, sapien.Pose(layout["robot"]["root_xyz_m"]))

        def _load_scene(self, options):
            self.objects = {}
            floor = box("floor",2,2,(4.2,4.2,.10),"floor",z=-.05)
            for item in [floor, *layout["fixed"], *layout["movable"]]:
                builder = self.scene.create_actor_builder()
                half = np.array(item["size_m"])/2
                builder.add_box_collision(half_size=half)
                mat = sapien.render.RenderMaterial(base_color=colors[item["color"]])
                builder.add_box_visual(half_size=half, material=mat)
                builder.initial_pose = sapien.Pose(item["center_m"])
                self.objects[item["id"]] = (builder.build(name=item["id"]) if item["id"] in {o["id"] for o in layout["movable"]}
                                            else builder.build_static(name=item["id"]))

            # Fetch's base moves through planar joints. Apply the wheel-floor
            # filter used by ManiSkill's standard Fetch scene builders.
            from mani_skill.agents.robots.fetch import FETCH_WHEELS_COLLISION_BIT
            self.objects["floor"].set_collision_group_bit(
                group=2, bit_idx=FETCH_WHEELS_COLLISION_BIT, bit=1
            )

        def _initialize_episode(self, env_idx, options):
            self.agent.reset(self.agent.keyframes["rest"].qpos)
            self.agent.robot.set_pose(sapien.Pose(layout["robot"]["root_xyz_m"]))
            for obj in layout["movable"]:
                self.objects[obj["id"]].set_pose(sapien.Pose(obj["center_m"]))

        def evaluate(self):
            return {}

    env = gym.make("WalkingRoomPilot-v1", robot_uids="fetch", num_envs=1,
                   control_mode="pd_joint_pos", sim_backend="cpu", obs_mode="none",
                   reward_mode="none", render_mode="rgb_array")
    try:
        env.reset(seed=0)
        task = env.unwrapped
        def raw(pose):
            return pose.raw_pose.detach().cpu().numpy().reshape(-1).tolist()
        state = {name: raw(actor.pose) for name, actor in task.objects.items()}
        state["fetch"] = raw(task.agent.robot.pose)
        for obj in layout["fixed"] + layout["movable"]:
            if not np.allclose(state[obj["id"]][:3], obj["center_m"], atol=1e-4):
                raise RuntimeError("Scene mismatch: " + obj["id"])
        if not np.allclose(state["fetch"][:3], layout["robot"]["root_xyz_m"], atol=1e-4):
            raise RuntimeError("Fetch reset pose differs from layout")
        (output/"observed_poses.json").write_text(json.dumps(state, indent=2))
        if live_session is not None:
            return live_session(env)
        frame = env.render()
        if hasattr(frame,"detach"):
            frame = frame.detach().cpu().numpy()
        if frame.ndim == 4:
            frame = frame[0]
        imageio.imwrite(output/"room.png", frame)
        if gif:
            from PIL import Image, ImageDraw
            frames = []
            def record(stage):
                pixels = env.render()
                if hasattr(pixels, "detach"):
                    pixels = pixels.detach().cpu().numpy()
                image = Image.fromarray(np.asarray(pixels).reshape(frame.shape)).convert("RGB")
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 245, 24), fill="black")
                draw.text((7, 5), stage, fill="white")
                frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE))
            record("initial")
            try:
                floor_grasp_trial(env, output, layout, destination_xy, record, base_retreat)
            finally:
                record("final frame")
                path = output / "relocation.gif"
                frames[0].save(path, save_all=True, append_images=frames[1:],
                               duration=100, loop=0, optimize=False)
                print("GIF:", path.resolve(), flush=True)
        elif floor_grasp:
            floor_grasp_trial(env, output, layout, destination_xy, base_retreat=base_retreat)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["initial","side-storage","north-lane"], default="initial")
    parser.add_argument("--render", action="store_true", help="Build and render the ManiSkill scene on HPC.")
    parser.add_argument("--floor-grasp", action="store_true", help="Run the nearby-base floor pickup in the initial room.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/walking_room"))
    parser.add_argument("--execute-plan", type=Path, help="Execute a planner JSON from a nearby, fixed base")
    parser.add_argument("--scene", type=Path, help="Initial room JSON used by the planner")
    parser.add_argument("--gif", action="store_true", help="Record a close-up of the relocation trial")
    parser.add_argument("--base-retreat", action="store_true", help="Back away after placement until both walking routes clear")
    args = parser.parse_args()
    if args.base_retreat and not args.execute_plan:
        parser.error("--base-retreat requires --execute-plan")
    if args.gif and not args.execute_plan:
        parser.error("--gif requires --execute-plan")
    if args.execute_plan:
        if args.floor_grasp or args.layout != "initial":
            parser.error("--execute-plan runs its own pickup in the initial layout")
        source = args.scene or args.output_root / "initial" / "scene.json"
        scene = json.loads(source.read_text())
        xy = read_destination(args.execute_plan, scene)
        x, y = scene["movable"][0]["center_m"][:2]
        scene["planner_parked_robot"] = deepcopy(scene["robot"])
        # Treat the stance as an experimental reset. No navigation is simulated.
        preflight = configure_working_stance(scene, xy, args.base_retreat)
        print("Working stance preflight:", preflight, flush=True)
        scene["layout"] = "floor-relocation"
        output = args.output_root / "floor-relocation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True)
        (output/"scene.json").write_text(json.dumps(scene, indent=2))
        print("Relocation output:", output.resolve(), flush=True)
        render_scene(scene, output, floor_grasp=True, destination_xy=xy, gif=args.gif, base_retreat=args.base_retreat)
        return
    if args.scene:
        parser.error("--scene is used with --execute-plan")
    scene = make_layout(args.layout)
    if args.floor_grasp:
        if args.layout != "initial":
            parser.error("--floor-grasp uses the initial cube position")
        source = args.output_root / "initial" / "scene.json"
        if source.is_file():
            scene = json.loads(source.read_text())
        cube = next(o for o in scene["movable"] if o["id"] == "cube")
        x, y, _ = cube["center_m"]
        scene["robot"]["root_xyz_m"] = [x-.50, y, 0.]
        scene["robot"]["yaw_rad"] = 0.
        scene["layout"] = "floor-grasp"
        output = args.output_root / "floor-grasp"
        output.mkdir(parents=True, exist_ok=True)
        (output/"scene.json").write_text(json.dumps(scene, indent=2))
        print("Floor pilot output:", output.resolve(), flush=True)
        render_scene(scene, output, floor_grasp=True)
        return
    checks = {k: route_exists(scene,r) for k,r in scene["routes"].items()}
    expected = {"initial":(False,True), "side-storage":(True,True),"north-lane":(True,False)}
    if tuple(checks[k] for k in ("requested","protected")) != expected[args.layout]:
        raise RuntimeError(f"Unexpected route result: {checks}")
    output = args.output_root / args.layout
    output.mkdir(parents=True,exist_ok=True)
    (output/"scene.json").write_text(json.dumps(scene,indent=2))
    (output/"route_check.json").write_text(json.dumps(checks,indent=2))
    print(f"{args.layout}: {checks}", flush=True)
    if args.render:
        render_scene(scene,output)
    print(output.resolve())


if __name__ == "__main__":
    main()
