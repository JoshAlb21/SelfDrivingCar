"""Human driving or random/reference RL environment smoke test."""
import argparse
from rl_sd_car.envs.car_game.game import create_game
from rl_sd_car.envs.sd_car_env import SdCarEnv, reference_action


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["manual", "random", "reference"], default="manual")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    if args.mode == "manual":
        if args.headless:
            p.error("manual mode requires a display")
        game = create_game(render_mode="human")
        try:
            game.run_game_loop()
        finally:
            game.close()
        return
    env = SdCarEnv(render_mode=None if args.headless else "human", action_mode="continuous" if args.mode == "reference" else "discrete")
    try:
        obs, info = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        total = 0
        for _ in range(args.steps):
            obs, reward, terminated, truncated, info = env.step(reference_action(env) if args.mode == "reference" else env.action_space.sample())
            total += reward
            if not args.headless and env.environment.exit:
                break
            if terminated or truncated:
                print(info, "return", total)
                obs, info = env.reset()
                total = 0
    finally:
        env.close()


if __name__ == "__main__":
    main()
