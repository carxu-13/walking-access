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


def render_scene(layout, output):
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
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["initial","side-storage","north-lane"], default="initial")
    parser.add_argument("--render", action="store_true", help="Build and render the ManiSkill scene on HPC.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/walking_room"))
    args = parser.parse_args()
    scene = make_layout(args.layout)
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
