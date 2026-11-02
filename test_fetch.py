from pathlib import Path

import gymnasium as gym
import mani_skill.envs
import matplotlib

matplotlib.use("Agg")  # Render to a file without a desktop window.
import matplotlib.pyplot as plt
import torch


def main():
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    print("CUDA available:", torch.cuda.is_available())
    print("Loading Fetch...")

    env = gym.make(
        "PickCube-v1",
        robot_uids="fetch",
        num_envs=1,
        obs_mode="state",
        sim_backend="cpu",
        render_mode="rgb_array",
    )

    try:
        obs, info = env.reset(seed=0)
        print("Environment loaded.")
        print("Action space:", env.action_space)

        frame = env.render()

        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()

        if frame.ndim == 4:
            frame = frame[0]

        image_path = output_dir / "fetch_initial.png"
        plt.imsave(image_path, frame)

        print(f"Saved image: {image_path}")

    finally:
        env.close()


if __name__ == "__main__":
    main()