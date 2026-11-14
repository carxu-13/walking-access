"""Build the shared walking-room pilot. Run --help for the three reset layouts."""
import argparse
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
        vertices[link.name] = np.vstack(parts)
    return vertices


def floor_grasp_trial(env, output):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from fetch_executor import ARM_NAMES, ArmModel, array, transform

    task = env.unwrapped
    agent, cube = task.agent, task.objects["cube"]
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
    grip = 1.
    model = ArmModel(agent.urdf_arm_ik_path)

    fingers = (agent.finger1_link, agent.finger2_link)
    geometry = finger_vertices(agent.urdf_path, fingers)
    # With the commanded top-down rotation, local +X points down.
    tip_extension = max(float(v[:, 0].max()) for v in geometry.values())
    tip_clearance = .012  # Above the room floor surface (world z = 0).
    target_z = None
    report["tip_extension_m"] = tip_extension

    def step(q):
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        action[..., :7] = q
        action[..., 7] = grip
        action[..., 8:11] = np.clip((body_goal - joints()[body]) / .1, -.1, .1)
        _, _, _, truncated, _ = env.step(action)
        report["steps"] += 1
        if array(truncated).any():
            raise RuntimeError("Episode time limit reached")
        now = transform(agent.base_link.pose)
        if np.linalg.norm(now[:2, 3] - base[:2, 3]) > .01:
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
        if report["stage"] in ("descend","close","lift") and min(heights.values()) < .002:
            raise RuntimeError("Finger mesh came within 2 mm of floor; see last_sample in report")

    def reach(pose, restarts=False):
        nonlocal target_z
        target_z = float(pose[2,3])
        start = joints()[arm].copy()
        q = model.solve(pose, start, transform(agent.torso_lift_link.pose), restarts)
        count = max(8, math.ceil(1.5 * max(abs(q-start))/.02))
        for t in np.linspace(0, 1, count+1)[1:]:
            step(start + t*t*(3-2*t)*(q-start))
        stable = 0
        for _ in range(80):
            step(q)
            actual = transform(agent.tcp.pose)
            distance = np.linalg.norm(actual[:3, 3]-pose[:3, 3])
            angle = Rotation.from_matrix(actual[:3,:3].T @ pose[:3,:3]).magnitude()
            tolerance = .003 if report["stage"] == "descend" else .008
            stable = stable+1 if distance <= tolerance and angle <= .05 else 0
            if stable >= 5:
                return
        raise RuntimeError(f"TCP tracking error {distance*1000:.1f} mm, {angle:.3f} rad")

    def stage(name):
        report["stage"] = name
        print("Floor pilot:", name, flush=True)

    try:
        controllers = agent.controller.controllers
        if (list(controllers) != ["arm","gripper","body","base"] or
            env.action_space.shape[-1] != 13 or controllers["arm"].config.normalize_action or
            controllers["arm"].config.use_delta or [j.name for j in controllers["arm"].joints] != ARM_NAMES):
            raise RuntimeError("Expected Fetch pd_joint_pos controller")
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
        report["success"] = True
        print(f"PASS: held cube {report['cube_rise_m']*100:.1f} cm above start")
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["final_cube_xyz_m"] = cube_xyz().tolist()
        (output/"floor_grasp_result.json").write_text(json.dumps(report, indent=2))


def render_scene(layout, output, floor_grasp=False):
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

    @register_env("WalkingRoomPilot-v1", max_episode_steps=2000)
    class WalkingRoom(BaseEnv):
        SUPPORTED_ROBOTS = ["fetch"]
        SUPPORTED_REWARD_MODES = ["none"]

        @property
        def _default_human_render_camera_configs(self):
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
                self.objects[item["id"]] = (builder.build(name=item["id"]) if item["id"]=="cube"
                                            else builder.build_static(name=item["id"]))

        def _initialize_episode(self, env_idx, options):
            self.agent.reset(self.agent.keyframes["rest"].qpos)
            self.agent.robot.set_pose(sapien.Pose(layout["robot"]["root_xyz_m"]))
            self.objects["cube"].set_pose(sapien.Pose(layout["movable"][0]["center_m"]))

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
        frame = env.render()
        if hasattr(frame,"detach"):
            frame = frame.detach().cpu().numpy()
        if frame.ndim == 4:
            frame = frame[0]
        imageio.imwrite(output/"room.png", frame)
        if floor_grasp:
            floor_grasp_trial(env, output)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["initial","side-storage","north-lane"], default="initial")
    parser.add_argument("--render", action="store_true", help="Build and render the ManiSkill scene on HPC.")
    parser.add_argument("--floor-grasp", action="store_true", help="Run the nearby-base floor pickup in the initial room.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/walking_room"))
    args = parser.parse_args()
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
