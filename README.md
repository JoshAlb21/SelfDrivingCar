# SelfDrivingCar — reinforcement learning in a 2D driving simulator

A small Pygame driving simulator that learns to complete a closed race track using reinforcement learning. The agent observes simulated range sensors, its vehicle dynamics and local route geometry, then controls acceleration, braking and steering in real time.

**Best validated policy: Truncated Quantile Critics (TQC).** It completed **20/20 held-out laps**, with no collisions and a mean simulated lap time of **13.03 seconds** on the original track.

## Autonomous driving demo

[![TQC policy completing a full lap on the original track](images/tqc-replay.gif)](images/tqc-replay.mp4)

[Watch / download the full-quality MP4 replay](images/tqc-replay.mp4)

Actual deterministic replay of the selected TQC checkpoint (training seed 42, checkpoint at 50,000 interactions, held-out start seed 1001). The car completes the lap in 129 decisions (12.9 simulated seconds); the clip holds the final frame briefly. The green rays visualize the seven distance sensors.

## How the simulator and model interact

The policy is a **feed-forward neural network**, not an image classifier or a trajectory predictor. Its task is local, map-guided driving. A manually traced centerline gives the agent local route information; no camera image or expert driving demonstration is used in training.

```mermaid
flowchart LR
    A["Simulated sensors + route geometry"] --> B["19-dimensional observation"]
    B --> C["Policy network (MLP)"]
    C --> D["Throttle and steering"]
    D --> E["Kinematic bicycle simulator"]
    E --> A
    E --> F["Progress, reward, episode status"]
    F -. "Training only" .-> G["Experience replay + critics"]
    G -. "Policy update" .-> C
```

At each decision, the environment executes six physics steps at **60 Hz**, so the policy acts at **10 Hz**. The next observation and reward are calculated from the resulting state. Rendering is independent of the physics; the model can train and evaluate without a display.

### Model input — 19 numerical features

The observation is a `float32` vector of shape `(19,)`, clipped to `[-1, 1]`. Distance sensors themselves occupy `[0, 1]`. Angles are encoded as sine and cosine to avoid discontinuities at the angle wraparound.

| Indices (zero-based) | Input | Description / normalization |
|---|---|---|
| 0–6 | Seven range sensors (simulated lidar) | Left to right: +90°, +60°, +30°, 0°, −30°, −60°, −90° relative to the car. Distance to the road boundary divided by 300 pixels (7.5 m); 1 means no hit within range. |
| 7 | Longitudinal speed | Speed / 11 m/s |
| 8 | Current steering angle | Steering angle / 32° |
| 9 | Current acceleration | Acceleration / 4.5 m/s², clipped |
| 10 | Lateral tracking error | Signed distance from the reference centerline / 2 m |
| 11–12 | Relative heading | sin and cos of route tangent heading minus car heading |
| 13–14 | 2 m lookahead direction | sin and cos of bearing to the centerline lookahead point relative to the car heading |
| 15–16 | 4 m lookahead direction | Same representation at 4 m |
| 17–18 | 6 m lookahead direction | Same representation at 6 m |

The range sensors provide information about nearby road boundaries. Speed, steering and acceleration describe the current motion. Centerline error, heading and the three lookahead points provide directional context for upcoming bends.

The observation does **not** contain the complete simulator state (for example the episode's accumulated progress and stall counter). It is designed as a useful local control representation, not a fully observed Markov state.

### Model output — acceleration and steering

For TQC, SAC, PPO and CrossQ the policy outputs a continuous vector:

```python
action = [throttle, steering]  # each value in [-1, 1]
```

| Output | Negative | Zero | Positive |
|---|---|---|---|
| `throttle` | Brake | Coast | Accelerate |
| `steering` | Right | Center | Left |

For example, `[0.8, -0.3]` requests 80% forward acceleration and a moderate right steering target. The environment applies acceleration ramps, maximum speed (11 m/s), steering angle and steering-rate limits. RL does not reverse.

DQN and QR-DQN instead choose an integer action from nine combinations: three throttle levels `{-1, 0, +1}` crossed with three steering levels `{-1, 0, +1}`.

The output is a **control command**, not a predicted position, speed, route or future reward. The simulator determines the actual next pose.

## Reinforcement learning

At each interaction the environment returns `(observation, reward, terminated, truncated, info)`. There is no labeled dataset or supervised target steering angle: the learner starts from randomly initialized networks and learns from its own interactions.

The reward favors real progress along the track rather than speed alone:

```text
reward = signed_forward_progress_m
         - 0.02                       # time cost
         - 0.008 * min(abs(lateral_error_m), 2)
         - 10                         # on collision
         - 5                          # on stall, if not already a collision
         + 15                         # successful full lap, no collision
```

The failure and success terms apply only to their corresponding events. Negative progress is penalized. Collision, stall or completion of one lap terminates an episode; the 1,200-decision (120-second) limit truncates it. The environment resets to seeded randomized positions, headings and speeds along the same route.

### Why TQC is the best model in this experiment

**Truncated Quantile Critics (TQC)** is an off-policy, maximum-entropy actor–critic method related to Soft Actor-Critic (SAC). Rather than predicting a single expected return, multiple distributional critics estimate quantiles of the possible discounted return for a state–action pair. Truncating the optimistic tail can reduce Q-value overestimation during learning.

In this project:

- **Actor:** 19 inputs → two 128-unit hidden layers → parameters of a two-dimensional squashed Gaussian action distribution. It samples continuous actions during training; the deterministic actor produces throttle and steering at inference.
- **Critics:** two networks, each with two 128-unit hidden layers, take the observation and action and estimate 25 return quantiles. The target critics produce 50 values in total; the highest four (two per critic in the configuration, removed from the pooled sorted values) are discarded when building the Bellman target. The remaining 46 values train the critics through quantile Huber loss.
- **Learning:** previously collected transitions are sampled from a replay buffer. The critics learn to evaluate actions; the actor learns actions that maximize estimated return while the entropy term encourages exploration. The discount factor is 0.99; the learning rate is 0.0003; the buffer holds 100,000 transitions, batch size is 128, and training starts after 1,000 steps. The entropy coefficient is learned (initial value 0.1).
- **Inference:** just the trained actor is needed to map the current observation to two bounded controls. Critics and replay buffer are training components, not runtime sensors or required action inputs.

TQC achieved full development and held-out lap completion, with the highest development-selected rank and a mean lap time of 13.03 seconds. Its performance is specific to this simulated track; truncation is not a safety guarantee.

References: [TQC paper (ICML 2020)](https://proceedings.mlr.press/v119/kuznetsov20a.html) · [SB3-Contrib TQC implementation](https://sb3-contrib.readthedocs.io/en/master/modules/tqc.html).

## Compared models and results

Six RL algorithms were tested with a shared simulator, reward and observation representation. All learned policies were trained from scratch. Two action-space types were used, as indicated below.

| Model | Action space | Learning approach |
|---|---|---|
| DQN | Discrete | Learns expected Q-values for each of the nine actions using off-policy replay |
| QR-DQN | Discrete | Learns a return distribution (quantiles) rather than one Q-value per action |
| PPO | Continuous | On-policy actor–critic with a clipped policy objective |
| SAC | Continuous | Off-policy maximum-entropy actor–critic with replay |
| TQC | Continuous | Distributional critics with truncated target quantiles to reduce overestimation |
| CrossQ | Continuous | Off-policy actor–critic using batch renormalization rather than conventional target networks |

The best checkpoint of each run was selected exclusively using **eight development start seeds** (101–108), ranked by success rate, then lap progress, then return. Each selected policy was evaluated deterministically on **20 held-out start seeds** (1001–1020) on the same road. No test seed was used to select checkpoints. Each decision represents 0.1 simulated seconds.

| Algorithm / training seed | Training steps completed | Selected step | Dev success | Held-out success | Mean successful lap |
|---|---:|---:|---:|---:|---:|
| DQN / 42 | 60,000 | 50,000 | 62.5% | 7/20 (35%) | 12.73 s |
| DQN / 43 | 60,000 | 30,000 | 87.5% | 7/20 (35%) | 13.67 s |
| QR-DQN / 42 | 60,000 | 50,000 | 100% | 15/20 (75%) | 14.85 s |
| QR-DQN / 43 | 60,000 | 60,000 | 75% | 16/20 (80%) | 14.61 s |
| PPO / 42 | 61,440 | 61,440 | 37.5% | 8/20 (40%) | 14.44 s |
| PPO / 42 extended | 122,880 | 120,000 | 100% | 20/20 (100%) | 14.76 s |
| SAC / 42 | 60,000 | 50,000 | 100% | 20/20 (100%) | 14.77 s |
| **TQC / 42** | **60,000** | **50,000** | **100%** | **20/20 (100%)** | **13.03 s** |
| CrossQ / 42 | 40,000 | 10,000 | 100% | 20/20 (100%) | 19.15 s |
| CrossQ / 43 | 30,000 | 30,000 | 100% | 19/20 (95%) | 15.92 s |

Lap times are means over successful laps only; they must not be interpreted without the completion rate. Budgets differ (PPO was extended, CrossQ seed 42 stopped after its last fully saved 40k checkpoint); this is a practical comparison, not a controlled claim of universal algorithm superiority.

CrossQ also showed promising sample efficiency: seed 42 reached full development success at 10,000 interactions. Random actions (continuous and discrete) each completed **0/20** laps. The map-guided pure-pursuit diagnostic completed **20/20** in both modes (continuous 43.65 s; discrete 52.68 s), but was not used to train the learned policies.

See the [full benchmark report](model/v1/README.md) and [machine-readable results](model/v1/benchmarks.json). Generalization to unseen tracks, real vehicles, more seeds and different sensor conditions has not been demonstrated.

## Simulator and v1 repairs

The original v0 environment advanced physics inside `render()`. Headless training used `render_mode=None`, so actions did not move the car; the episode immediately truncated because the reset track history was false. Rendering twice in human mode introduced unreported transitions. v1 separates simulation, observation, reward and rendering:

- **Physics:** a simplified kinematic bicycle model with midpoint integration, curvature `tan(steering) / wheelbase`, acceleration and braking ramps, steering rate and smooth centering. The original sprite and road bitmap are retained. The rotated footprint is checked at each physics substep.
- **Sensors:** seven raycasts against a cached road mask; normalized distances reflect the current vehicle pose.
- **Episodes:** reproducible seeded resets, proper success/failure termination, a distinct time-limit truncation, and no display requirement.
- **Reward:** actual signed route progress, small lateral and time penalties, explicit collision/stall penalties and a lap-completion bonus.

This is simulational, map-guided RL, not a real-world vehicle dynamics model or perception-only autonomous driving system.

## Quick start

Python 3.10+ (tested with Python 3.12.16; Pygame 2.6.1, Gymnasium 1.2.3, PyTorch 2.8 CPU, Stable-Baselines3 and SB3-Contrib 2.7.1).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e '.[rl,test]'
python run_rl_env.py --mode manual
```

**Controls:** Up accelerates; Down brakes, then reverses after stopping. Left/Right turn; steering returns smoothly to center. Space brakes, Backspace resets. Close the window to quit.

Try the rule-based pure-pursuit diagnostic (not a learned policy):

```bash
python run_rl_env.py --mode reference --steps 600
```

Use the Gymnasium API without a display:

```python
import gymnasium as gym
import rl_sd_car

env = gym.make("sd-v1", action_mode="continuous", render_mode=None)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step([1.0, 0.0])
env.close()
```

## Train and evaluate

```bash
# Train the TQC policy on CPU
python train_rl_env.py --algo tqc --steps 60000 --seed 42 --out runs

# Evaluate the development-selected checkpoint on held-out starts
python -m rl_sd_car.benchmark evaluate --algo tqc \
  --model runs/tqc-seed42/best.zip --output runs/tqc-seed42/test.json

# Visual replay of a locally trained policy
python run_trained_model.py --algo tqc --model runs/tqc-seed42/best.zip

# Regression tests
python -m pytest -q
```

Use `--algo dqn|qrdqn|ppo|sac|tqc|crossq`. Training is headless, stores development history, best checkpoint, final model, and a replay buffer for resuming off-policy learning. Use `--resume` in the same run directory only after a fully finished run. This continues weights and replay but does not restore all RNG states or exact original learning-rate/exploration scheduling. Set `--headless` when evaluating from a terminal without graphics. Training/testing are local; no W&B or remote monitoring is initialized.

The public repository contains evaluation documentation and demo media. Serialized trained policies are supplied to the owner separately; copy a trusted checkpoint into `model/v1` or train locally as above. Model checkpoint files use executable Python serialization; load only trusted checkpoints from this project.

The old `model/dqn_rl_car1.zip`, `callback/best_model.zip`, and `setup/requirements.txt` are historical artifacts. The v0 weights use incompatible state/action definitions and must not be loaded into sd-v1. Old monitor data is retained for comparison, not as evidence of valid v1 learning.

## Project structure

| Path | Purpose |
|---|---|
| `rl_sd_car/envs/sd_car_env.py` | Gymnasium environment, observations and actions |
| `rl_sd_car/envs/car_game/` | Vehicle model, sensors, track geometry, collision and reward |
| `rl_sd_car/benchmark.py` | Training algorithms, checkpoint selection and evaluation |
| `model/v1/` | Verified benchmark report and results |
| `tests/` | Physics and environment unit/regression tests |

## Original track

![Original track](images/env_road.png)
