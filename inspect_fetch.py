from importlib.metadata import version

import gymnasium as gym
import mani_skill.envs


def main():
    print("ManiSkill version:", version("mani_skill"))

    env = gym.make(
        "PickCube-v1",
        robot_uids="fetch",
        control_mode="pd_ee_delta_pose",
        num_envs=1,
        obs_mode="state",
        sim_backend="cpu",
        render_mode="rgb_array",
    )

    try:
        env.reset(seed=0)
        task = env.unwrapped
        agent = task.agent

        print("\nAgent class:", type(agent).__name__)
        print("Control mode:", getattr(agent, "control_mode", "Not exposed"))
        print(
            "Supported control modes:",
            getattr(agent, "supported_control_modes", "Not exposed"),
        )
        print("Action space:", env.action_space)

        print("\nActive joints:")
        for joint in agent.robot.get_active_joints():
            print(joint.name)

        print("\nJoint positions:")
        print(agent.robot.get_qpos())

        print("\nController:")
        print(agent.controller)
        print("\nComponent controller configurations:")
        for name, controller in agent.controller.controllers.items():
            print(f"\n{name}:")
            print(controller.config)

        print("\nCube pose:")
        print(task.cube.pose)
        tcp = getattr(agent, "tcp", None)
        if tcp is not None:
            print("\nTool-center-point pose:")
            print(tcp.pose)

    finally:
        env.close()


if __name__ == "__main__":
    main()