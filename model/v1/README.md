# Validated v1 policies

Checkpoints were selected by development lap success, then progress, then return, not by the held-out results. All learned policies start from random network initialization. Same original bitmap; unseen randomized starting states, not unseen tracks.

20 held-out start seeds per policy, 8 separate development starts. Training steps are 0.1s agent transitions. Physics executes six 60 Hz substeps per transition. See [benchmarks.json](benchmarks.json) for aggregated evaluation results and checkpoint selection. The complete episode logs and serialized weights are delivered separately to the repository owner; this public directory contains evaluation documentation only.

| Algorithm / training seed | Completed budget | Selected checkpoint | Dev success | Held-out laps |
|---|---:|---:|---:|---:|
| DQN /42 | 60,000 | 50,000 | 62.5% | 7/20 |
| DQN /43 | 60,000 | 30,000 | 87.5% | 7/20 |
| QR-DQN /42 | 60,000 | 50,000 | 100% | 15/20 |
| QR-DQN /43 | 60,000 | 60,000 | 75% | 16/20 |
| PPO /42 | 61,440 | 61,440 | 37.5% | 8/20 |
| PPO /42 extended | 122,880 | 120,000 | 100% | 20/20 |
| SAC /42 | 60,000 | 50,000 | 100% | 20/20 |
| TQC /42 | 60,000 | 50,000 | 100% | 20/20 |
| CrossQ /42 | 40,000 completed checkpoint | 10,000 | 100% | 20/20 |
| CrossQ /43 | 30,000 | 30,000 | 100% | 19/20 |

CrossQ /42 was stopped between checkpoints after repeated 8/8 development success (latest fully saved checkpoint at 40,000; no held-out evaluation used to stop). CrossQ /43 second seed had smaller budget. TQC was the development-selected champion; its 20 held-out successful laps averaged about 13.0 simulated seconds. CrossQ achieved full dev success earliest (at 10,000 interactions for seed 42); do not generalize from one environment or two seeds.

Random continuous/discrete: 0/20 full laps. Pure-pursuit diagnostic continuous/discrete: 20/20 full laps respectively; never supplied to RL training.

## Run

Obtain the trusted private trained-policy bundle from the project owner and copy the corresponding ZIP checkpoints from its model directory into this folder. Alternatively, train them locally using the commands in the repository README. The public Git repository intentionally does not host executable serialized policies.

```bash
python run_trained_model.py --algo tqc --model model/v1/tqc.zip
python run_trained_model.py --algo qrdqn --model model/v1/qrdqn.zip
python run_trained_model.py --algo sac --model model/v1/sac.zip
python run_trained_model.py --algo ppo --model model/v1/ppo.zip
python run_trained_model.py --algo crossq --model model/v1/crossq.zip
```

Use `--headless` for direct evaluation. The separately supplied model files are selected inference/training checkpoints, not complete replay buffers. For a reproducible fresh training run use `train_rl_env.py`. The legacy v0 saved weights are incompatible with v1.
