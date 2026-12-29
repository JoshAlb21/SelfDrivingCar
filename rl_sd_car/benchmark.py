"""Local, reproducible RL training and evaluation. No external logging or network calls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Callable

# Set before importing torch/numpy when launched as a program.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import torch
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import QRDQN, TQC, CrossQ

from rl_sd_car.envs.sd_car_env import SdCarEnv

ALGORITHMS = {"dqn": DQN, "qrdqn": QRDQN, "ppo": PPO, "sac": SAC, "tqc": TQC, "crossq": CrossQ}
DISCRETE = {"dqn", "qrdqn"}
DEV_SEEDS = list(range(101, 109))
TEST_SEEDS = list(range(1001, 1021))


def action_mode(algo: str) -> str:
    return "discrete" if algo in DISCRETE else "continuous"


def make_env(algo: str, render_mode=None, max_steps=1200):
    return SdCarEnv(action_mode=action_mode(algo), render_mode=render_mode,
                    max_steps=max_steps, random_start=True)


def evaluate_policy(agent: Callable, algo: str, seeds, render_mode=None, max_steps=1200, trace=False):
    """Use independent seeded episodes in a fresh environment; report task success, not just reward."""
    env = make_env(algo, render_mode=render_mode, max_steps=max_steps)
    rows = []
    trajectories = []
    try:
        for seed in seeds:
            obs, info = env.reset(seed=int(seed))
            env.action_space.seed(int(seed))
            total = 0.0
            points = []
            speeds = []
            lateral = []
            steer_changes = []
            previous_steer = float(env.car.steering)
            for steps in range(1, max_steps + 1):
                act = agent(obs, env)
                obs, reward, terminated, truncated, info = env.step(act)
                total += float(reward)
                speeds.append(float(env.car.velocity.x))
                lateral.append(abs(float(info.get("lateral_m", 0))))
                steer_changes.append(abs(float(env.car.steering) - previous_steer))
                previous_steer = float(env.car.steering)
                if trace:
                    car = env.environment.car
                    points.append([float(car.position.x), float(car.position.y), float(car.angle), float(car.velocity.x)])
                if render_mode == "human" and env.environment.exit:
                    info = {**info, "termination_reason": "user_quit"}
                    terminated = False
                    truncated = True
                    break
                if terminated or truncated:
                    break
            row = {
                "seed": int(seed), "return": total, "steps": steps,
                "success": bool(info.get("success", False)),
                "collision": bool(info.get("collision", False)),
                "progress_m": float(info.get("progress_m", 0)),
                "lap_fraction": float(info.get("lap_fraction", 0)),
                "termination_reason": str(info.get("termination_reason", "unknown")),
                "terminated": bool(terminated), "truncated": bool(truncated),
                "mean_speed_mps": float(np.mean(speeds)),
                "mean_abs_lateral_m": float(np.mean(lateral)),
                "mean_abs_steer_change_deg": float(np.mean(steer_changes)),
            }
            rows.append(row)
            if render_mode == "human" and env.environment.exit:
                break
            if trace:
                trajectories.append({"seed": int(seed), "points": points})
    finally:
        env.close()
    n = len(rows)
    summary = {
        "episodes": n, "success_rate": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "mean_lap_fraction": float(np.mean([min(1.0, r["lap_fraction"]) for r in rows])),
        "mean_progress_m": float(np.mean([r["progress_m"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_speed_mps": float(np.mean([r["mean_speed_mps"] for r in rows])),
        "mean_abs_lateral_m": float(np.mean([r["mean_abs_lateral_m"] for r in rows])),
        "mean_abs_steer_change_deg": float(np.mean([r["mean_abs_steer_change_deg"] for r in rows])),
        "success_steps": float(np.mean([r["steps"] for r in rows if r["success"]])) if any(r["success"] for r in rows) else None,
        "rows": rows,
    }
    if trace:
        summary["trajectories"] = trajectories
    return summary


def make_model(algo, env, seed):
    common = dict(seed=seed, device="cpu", verbose=0, gamma=0.99)
    net = dict(net_arch=[128, 128])
    if algo in DISCRETE:
        opts = dict(learning_rate=3e-4, buffer_size=100_000, learning_starts=1000,
                    batch_size=64, train_freq=4, gradient_steps=1, target_update_interval=1000,
                    exploration_fraction=0.30, exploration_final_eps=0.05, policy_kwargs=net)
        if algo == "qrdqn":
            opts["policy_kwargs"] = dict(net_arch=[128, 128], n_quantiles=25)
        return ALGORITHMS[algo]("MlpPolicy", env, **common, **opts)
    if algo == "ppo":
        return PPO("MlpPolicy", env, **common, learning_rate=3e-4, n_steps=512,
                   batch_size=128, n_epochs=10, gae_lambda=0.95, ent_coef=0.005,
                   clip_range=0.2, policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))
    cont = dict(learning_rate=3e-4, buffer_size=100_000, learning_starts=1000,
                batch_size=128, train_freq=1, gradient_steps=1, ent_coef="auto_0.1",
                policy_kwargs=net)
    if algo == "tqc":
        cont["policy_kwargs"] = dict(net_arch=[128, 128], n_quantiles=25, n_critics=2)
        cont["top_quantiles_to_drop_per_net"] = 2
    if algo == "crossq":
        cont["learning_rate"] = 1e-3
        cont["policy_kwargs"] = dict(net_arch=dict(pi=[128, 128], qf=[256, 256]),
                                     renorm_warmup_steps=1000)
    return ALGORITHMS[algo]("MlpPolicy", env, **common, **cont)


def rank(stats):
    # Predeclared dev-only model selection: finish a lap, then distance, then reward.
    return (stats["success_rate"], stats["mean_lap_fraction"], stats["mean_return"])


def atomic_json(path, row):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


class TaskEvalCallback(BaseCallback):
    def __init__(self, algo, out, every, max_steps, existing=None):
        super().__init__(verbose=0)
        self.algo = algo
        self.out = Path(out)
        self.every = every
        self.max_steps = max_steps
        self.history = existing or []
        self.best_rank = max((rank(x) for x in self.history), default=(-1, -1, -1e9))
        self.next_eval = 0
        self.start = time.monotonic()

    def _on_training_start(self):
        self.next_eval = (self.num_timesteps // self.every + 1) * self.every

    def evaluate(self):
        t = time.monotonic()
        stats = evaluate_policy(lambda obs, _: self.model.predict(obs, deterministic=True)[0],
                                self.algo, DEV_SEEDS, max_steps=self.max_steps)
        stats.update(step=int(self.num_timesteps), seconds=time.monotonic() - self.start)
        self.history.append(stats)
        if rank(stats) > self.best_rank:
            self.best_rank = rank(stats)
            self.model.save(self.out / "best.zip")
            atomic_json(self.out / "best_dev.json", stats)
        self.model.save(self.out / "checkpoint.zip")
        # Save RNG and buffer only on final, to keep periodic evaluations lightweight.
        atomic_json(self.out / "dev_history.json", self.history)
        print(f"{self.algo} steps={self.num_timesteps} dev_success={stats['success_rate']:.3f} "
              f"progress={stats['mean_lap_fraction']:.3f} reward={stats['mean_return']:.2f} "
              f"eval_seconds={time.monotonic()-t:.1f}", flush=True)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval = (self.num_timesteps // self.every + 1) * self.every
        return True

    def _on_training_end(self):
        if not self.history or self.history[-1]["step"] != self.num_timesteps:
            self.evaluate()


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.out) / f"{args.algo}-seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    envs = args.n_envs if args.algo == "ppo" else 1
    vec = DummyVecEnv([lambda: Monitor(make_env(args.algo, max_steps=args.max_steps)) for _ in range(envs)])
    vec.seed(args.seed)
    try:
        existing = []
        if args.resume:
            if not (out / "final.zip").exists():
                raise FileNotFoundError("Cannot resume: no final.zip")
            model = ALGORITHMS[args.algo].load(out / "final.zip", env=vec, device="cpu")
            if args.algo != "ppo":
                if not (out / "replay.pkl").exists():
                    raise FileNotFoundError("Cannot resume off-policy training without replay buffer")
                model.load_replay_buffer(out / "replay.pkl")
            existing = json.loads((out / "dev_history.json").read_text())
        else:
            if (out / "dev_history.json").exists():
                raise RuntimeError(f"Run already exists: {out}; choose a fresh --out or --resume")
            model = make_model(args.algo, vec, args.seed)
        atomic_json(out / "config.json", {**vars(args), "action_mode": action_mode(args.algo),
                    "dev_seeds": DEV_SEEDS, "test_seeds": TEST_SEEDS})
        cb = TaskEvalCallback(args.algo, out, args.eval_every, args.max_steps, existing)
        started = time.monotonic()
        # Initial policy baselines and development evaluations never touch test seeds.
        if not args.resume:
            cb.init_callback(model)
            cb.evaluate()
        model.learn(total_timesteps=args.steps, callback=cb, reset_num_timesteps=not args.resume)
        model.save(out / "final.zip")
        if args.algo != "ppo":
            model.save_replay_buffer(out / "replay.pkl")
        atomic_json(out / "done.json", {"algo": args.algo, "seed": args.seed, "total_steps": int(model.num_timesteps),
                   "wall_seconds": time.monotonic() - started, "selected_by": "dev success, progress, reward"})
        print("TRAINING COMPLETE", args.algo, model.num_timesteps, flush=True)
    finally:
        vec.close()


def evaluate(args):
    torch.set_num_threads(args.threads)
    model = ALGORITHMS[args.algo].load(args.model, device="cpu")
    seeds = DEV_SEEDS if args.dev else TEST_SEEDS
    stats = evaluate_policy(lambda obs, _: model.predict(obs, deterministic=True)[0],
                            args.algo, seeds, max_steps=args.max_steps, trace=args.trace)
    stats.update(algo=args.algo, model=str(args.model), split="development" if args.dev else "heldout")
    atomic_json(args.output, stats)
    print(json.dumps({k:v for k,v in stats.items() if k not in ("rows","trajectories")},indent=2))


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command", required=True)
    tr=sub.add_parser("train")
    tr.add_argument("--algo",choices=list(ALGORITHMS),required=True)
    tr.add_argument("--steps",type=int,default=80_000)
    tr.add_argument("--seed",type=int,default=42)
    tr.add_argument("--eval-every",type=int,default=10_000)
    tr.add_argument("--max-steps",type=int,default=1200)
    tr.add_argument("--n-envs",type=int,default=4)
    tr.add_argument("--threads",type=int,default=1)
    tr.add_argument("--out",default="runs")
    tr.add_argument("--resume",action="store_true")
    ev=sub.add_parser("evaluate")
    ev.add_argument("--algo",choices=list(ALGORITHMS),required=True)
    ev.add_argument("--model",required=True)
    ev.add_argument("--max-steps",type=int,default=1200)
    ev.add_argument("--output",required=True)
    ev.add_argument("--threads",type=int,default=1)
    ev.add_argument("--dev",action="store_true")
    ev.add_argument("--trace",action="store_true")
    a=p.parse_args(argv)
    if a.command=="train":train(a)
    else:evaluate(a)


if __name__ == "__main__":
    cli()
