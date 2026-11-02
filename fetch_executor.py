"""Fetch grasp/lift diagnostic for ManiSkill 3.0.1, CPU physics, one environment.

Uses URDF-based numerical IK and interpolated joint commands, NOT collision-aware
motion planning. Do not count its results as accessibility-planner experiments.
Only the cube and goal are repositioned, once immediately after reset.
Installed robot assets and the robot's state are never rewritten/teleported.
"""
from pathlib import Path
import argparse
import json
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


def main():
    import gymnasium as gym
    import imageio.v2 as imageio
    import mani_skill.envs  # Registers environments.
    import sapien

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-x", type=float, default=-0.35)
    parser.add_argument("--cube-y", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fetch_executor"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"success": False, "stage": "setup", "collision_aware_planner": False}
    frames = []
    env = None
    try:
        env = gym.make("PickCube-v1", robot_uids="fetch", control_mode="pd_joint_pos",
                       num_envs=1, obs_mode="state", sim_backend="cpu",
                       render_mode="rgb_array", max_episode_steps=2000)
        env.reset(seed=0)
        task, agent = env.unwrapped, env.unwrapped.agent
        names = [joint.name for joint in agent.robot.get_active_joints()]
        arm_ids = [names.index(name) for name in ARM_NAMES]
        body_ids = [names.index(name) for name in agent.body_joint_names]
        base_ids = [names.index(name) for name in agent.base_joint_names]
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
        task.cube.set_pose(sapien.Pose([args.cube_x, args.cube_y, cube_z]))
        task.goal_site.set_pose(sapien.Pose([args.cube_x, args.cube_y, cube_z + 0.12]))
        gripper = 1.0
        steps = 0

        def step(arm_target):
            nonlocal steps
            current = qpos()
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            action[..., :7] = arm_target
            action[..., 7] = gripper
            # Body uses normalized deltas even though the arm uses absolute qpos.
            action[..., 8:11] = np.clip((body_target - current[body_ids]) / 0.1, -0.1, 0.1)
            _, _, _, truncated, info = env.step(action)
            steps += 1
            if steps % 2 == 0:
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
            return info

        def move_joints(target, tcp_target):
            start = qpos()[arm_ids]
            # Smooth interpolation, capped at ~0.02 rad per control step.
            count = max(15, int(np.ceil(1.5 * np.max(np.abs(target - start)) / 0.02)))
            for fraction in np.linspace(0, 1, count + 1)[1:]:
                weight = fraction * fraction * (3 - 2 * fraction)
                step(start + weight * (target - start))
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
                if stable_steps >= 5:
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
            solution = model.solve(target, qpos()[arm_ids],
                                   transform(agent.torso_lift_link.pose), restarts)
            move_joints(solution, target)
            actual = transform(agent.tcp.pose)
            distance = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            angle = float(np.linalg.norm(Rotation.from_matrix(
                target[:3, :3].T @ actual[:3, :3]).as_rotvec()))
            if distance > 0.008 or angle > 0.05:
                raise RuntimeError(f"Pose tracking failed: {distance * 1000:.1f} mm, {angle:.3f} rad.")

        def stage(name):
            report["stage"] = name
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
        # Lift from the revised grasp height.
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
        report["success"] = bool(all(checks[-10:]))
        report["steps"] = steps
        if not report["success"]:
            raise RuntimeError("Cube was not held at least 8 cm above its starting height.")
        print("PASS: verified grasp and sustained cube lift.")
    except Exception as error:
        report["error"] = str(error)
        print(f"STOP at {report['stage']}: {error}", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        (args.output_dir / "result.json").write_text(json.dumps(report, indent=2))
        if frames:
            imageio.mimsave(args.output_dir / "execution.gif", frames, duration=100, loop=0)
        print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
