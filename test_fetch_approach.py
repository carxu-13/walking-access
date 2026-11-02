from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs
import numpy as np
import torch


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def main():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    frames = []

    env = gym.make(
        "PickCube-v1",
        robot_uids="fetch",
        control_mode="pd_ee_delta_pose",
        num_envs=1,
        obs_mode="state",
        sim_backend="cpu",
        render_mode="rgb_array",
        max_episode_steps=400,
    )

    try:
        env.reset(seed=0)
        agent = env.unwrapped.agent

        def tcp_position():
            return to_numpy(agent.tcp.pose.p).reshape(-1, 3)[0].copy()

        def capture():
            frame = to_numpy(env.render())
            if frame.ndim == 4:
                frame = frame[0]
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = frame * 255
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            frames.append(frame.copy())

        def step(action):
            _, _, terminated, truncated, _ = env.step(action)
            capture()
            if (
                to_numpy(terminated).any()
                or to_numpy(truncated).any()
            ):
                raise RuntimeError("Episode ended before the motion test finished.")

        # Action order comes from your printed CombinedController.
        # +1 maps to the gripper's upper target: open fingers.
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        action[..., 6] = 1.0

        print("Opening gripper and allowing the robot to settle...")
        for _ in range(15):
            step(action)

        start = tcp_position()
        initial_joints = to_numpy(agent.robot.get_qpos()).copy()

        cube_position = to_numpy(env.unwrapped.cube.pose.p).reshape(-1, 3)[0].copy()

        # Move horizontally above the cube, without lowering the gripper.
        target = np.array(
            [
                cube_position[0],
                cube_position[1],
                max(start[2], cube_position[2] + 0.18),
            ],
            dtype=np.float32,
        )

        print("Cube position:", cube_position)

        print("Starting TCP position:", start)
        print("Target TCP position:  ", target)

        # For this upright, unrotated reset, root translation axes
        # align with world axes. Revisit this transformation once
        # the robot base turns or the scene changes.
        for step_index in range(180):
            current = tcp_position()
            error = target - current
            if step_index % 30 == 0:
                print(
                    f"Step {step_index}: "
                    f"distance to target = {np.linalg.norm(error) * 1000:.1f} mm"
                )
            if np.linalg.norm(error) < 0.003:
                break

            # Limit each requested Cartesian displacement to 2 mm.
            requested_delta = np.clip(error, -0.002, 0.002)

            action[:] = 0.0
            action[..., :3] = requested_delta / 0.1
            action[..., 6] = 1.0

            # Rotation, body, and base commands remain zero.
            step(action)

        # Keep recording briefly after movement.
        action[:] = 0.0
        action[..., 6] = 1.0
        for _ in range(15):
            step(action)

        final = tcp_position()
        final_joints = to_numpy(agent.robot.get_qpos())

        error_mm = np.linalg.norm(final - target) * 1000
        print("\nFinal TCP position:", final)
        print("Actual displacement:", final - start)
        print(f"Final position error: {error_mm:.2f} mm")
        print("Position check:", "PASS" if error_mm < 5 else "NOT YET")

        # Joint order is taken from your printed active-joint list.
        print(
            "Base x/y/yaw change:",
            final_joints[0, :3] - initial_joints[0, :3],
        )
        print(
            "Torso height change:",
            float(final_joints[0, 3] - initial_joints[0, 3]),
        )

        output_path = output_dir / "fetch_approach_test.gif"
        imageio.mimsave(
            output_path,
            frames,
            format="GIF",
            duration=100,  # milliseconds per frame; slowed for inspection
            loop=0,
        )
        print("Saved:", output_path.resolve())

    finally:
        env.close()


if __name__ == "__main__":
    main()