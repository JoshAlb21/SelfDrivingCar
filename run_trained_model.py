"""Run a saved v1 driving policy; the old sd-v0 checkpoints are not compatible."""
import argparse
from rl_sd_car.benchmark import ALGORITHMS, action_mode, evaluate_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=list(ALGORITHMS), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    model = ALGORITHMS[args.algo].load(args.model, device="cpu")
    stats = evaluate_policy(lambda obs, _: model.predict(obs, deterministic=True)[0], args.algo,
                            range(args.seed, args.seed + args.episodes),
                            render_mode=None if args.headless else "human")
    print({k:v for k,v in stats.items() if k != "rows"})


if __name__ == "__main__":
    main()
