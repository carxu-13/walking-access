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
        control_mode="pd_ee_delta_pos",
        num_envs=1,
        obs_mode="state",
        sim_backend="cpu",
        render_mode="rgb_array",
        max_episode_steps=600,
    )

    try:
        env.reset(seed=0)
        agent = env.unwrapped.agent
        print("Controller:", agent.controller)
        print("Action space:", env.action_space)
        assert env.action_space.shape[-1] == 9, "Unexpected action layout"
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
        action[..., 3] = 1.0

        print("Opening gripper and allowing the robot to settle...")
        for _ in range(15):
            step(action)
        print("\nMoving the base 15 cm forward...")

        def base_xy():
            return to_numpy(
                agent.robot.get_qpos()
            ).reshape(-1)[:2].copy()

        base_start = base_xy()
        previous_x = float(base_start[0])
        base_reached = False

        for base_step in range(100):
            travelled = float(base_xy()[0] - base_start[0])
            remaining = 0.15 - travelled

            if remaining <= 0.003:
                base_reached = True
                break

            action[:] = 0.0
            action[..., 3] = 1.0  # Keep gripper open.

            # Index 7 is forward base velocity in this 9-value mode.
            # For this reset, the robot faces approximately world +x.
            action[..., 7] = min(0.08, 2.0 * remaining)
            step(action)

            if (base_step + 1) % 20 == 0:
                current_x = float(base_xy()[0])
                print(
                    f"Base step {base_step + 1}: "
                    f"travelled {current_x - base_start[0]:.3f} m"
                )

                if current_x - previous_x < 0.002:
                    print("Base progress stalled; stopping this test.")
                    break

                previous_x = current_x

        # Stop the base and let the robot settle.
        action[:] = 0.0
        action[..., 3] = 1.0
        for _ in range(10):
            step(action)

        base_travel = base_xy() - base_start
        print("Actual base x/y travel:", base_travel)

        if not base_reached:
            imageio.mimsave(
                output_dir / "fetch_base_approach.gif",
                frames,
                format="GIF",
                duration=100,
                loop=0,
            )
            raise RuntimeError(
                "Base did not reach its approach position. "
                "Inspect fetch_base_stalled.gif before continuing."
            )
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
        arm = agent.controller.controllers["arm"]

        print("\n--- ARM DIAGNOSTICS ---")
        print("Controller configuration:")
        print(arm.config)

        print("\nTCP pose:")
        print(agent.tcp.pose)

        print("\nControlled gripper-link pose:")
        print(arm.ee_link.pose)

        print("\nController root-link pose:")
        print(arm.root_link.pose)

        # Compare actual arm positions with the controller's latest targets.
        actual = to_numpy(arm.qpos).reshape(-1)
        target_qpos = getattr(arm, "_target_qpos", None)

        if target_qpos is not None:
            commanded = to_numpy(target_qpos).reshape(-1)
            print("\nArm joint positions and commanded targets:")
            for joint, q, target_q in zip(
                arm.joints, actual, commanded
            ):
                print(
                    f"{joint.name:25s} "
                    f"actual={q:+.5f} "
                    f"target={target_q:+.5f} "
                    f"difference={target_q - q:+.5f}"
                )

        # Check proximity to joint limits.
        limits = to_numpy(agent.robot.get_qlimits()).reshape(-1, 2)
        positions = to_numpy(agent.robot.get_qpos()).reshape(-1)
        arm_names = {joint.name for joint in arm.joints}

        print("\nArm joint limits:")
        for joint, q, bounds in zip(
            agent.robot.get_active_joints(), positions, limits
        ):
            if joint.name in arm_names:
                lower, upper = bounds
                print(
                    f"{joint.name:25s} "
                    f"position={q:+.5f} "
                    f"limits=[{lower:+.5f}, {upper:+.5f}]"
                )
        output_path = output_dir / "fetch_position_only.gif"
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