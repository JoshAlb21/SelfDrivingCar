# SelfDrivingCar — deterministic 2-D simulator and reinforcement learning

A small Pygame driving game on the original hand-drawn road bitmap. Drive it with the keyboard or train a policy. The v1 environment fixes the original headless-training bug and uses a reproducible simulation timestep, signed progress reward, and separate rendering.

## Quick start

Python 3.10+ (tested with Python 3.12.16; Pygame 2.6.1, Gymnasium 1.2.3, PyTorch 2.8 CPU, Stable-Baselines3 and SB3-Contrib 2.7.1).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e '.[rl,test]'
python run_rl_env.py --mode manual
```

**Controls:** Up accelerates; Down brakes, then reverses after stopping. Left/Right turn; steering returns smoothly to center. Space brakes, Backspace resets. Close the window to quit. The original sprite and track are retained. The model is a simplified kinematic bicycle, not a real-world vehicle dynamics model.

Try a rule-based pure-pursuit diagnostic (not a learned policy):

```bash
python run_rl_env.py --mode reference --steps 600
```

Run the Gymnasium API without a display:

```python
import gymnasium as gym
import rl_sd_car
env = gym.make("sd-v1", action_mode="continuous", render_mode=None)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step([1.0, 0.0])
env.close()
```

## What changed?

The previous v0 environment advanced physics inside `render()`. Training called `SdCarEnv()` with the default `render_mode=None`, so no action moved the car; the episode immediately truncated because the reset track history was false. Rendering twice in human mode also introduced unreported transitions. The new `step` performs six 60 Hz simulation substeps regardless of rendering, calculates observations and reward on the resulting state, and returns separate terminal/truncation flags. Rendering is read-only except window event handling.

- **Physics:** signed longitudinal speed in m/s; midpoint bicycle integration, curvature tan(steering)/wheelbase; bounded acceleration, braking, coasting, steering rate and smooth centering. Manual reverse allowed, RL forward only. Road is a cached white-pixel mask; collision checks the rotated footprint every substep. Raycast distances normalized to [0,1] and computed at the current pose.
- **Actions:** 9 discrete throttle × steering combinations, or a continuous two-vector `[throttle, steering]` in [-1,1]. Positive steering = left, negative throttle = braking.
- **State:** float32 vector of 19 bounded values: seven lidar distances, speed/steering/acceleration, lateral tracking error, relative heading sin/cos, and relative directions to route lookahead points at 2/4/6 m. The virtual map and manually traced centerline are known to the agent; this is map-guided control, not perception-only or autonomous route discovery.
- **Reward:** actual signed route progress (m), small elapsed time and lateral deviation penalties, collision/stall penalties, bonus for completing one full lap. No speed-only bonus or positive reward for standing still.
- **Episode:** seeded random start/heading/speed perturbations along the original closed route. Task success, collision or stall terminate; step budget truncates. No rendering required for training. Window close truncates interactive play.
- **Evaluation:** select checkpoints by development lap completion rate, then progress and return. Test independently on fixed unseen start seeds on the **same track**, not new tracks. No demonstrations supplied to RL training.

## Train and evaluate

Algorithms implemented through official SB3/SB3-Contrib libraries: DQN and QR-DQN (discrete), PPO, SAC, TQC, CrossQ (continuous). They are not asserted universally state of the art. Reference controller is only a sanity check.

```bash
python train_rl_env.py --algo qrdqn --steps 60000 --seed 42 --out runs
python -m rl_sd_car.benchmark evaluate --algo qrdqn --model runs/qrdqn-seed42/best.zip --output runs/qrdqn-seed42/test.json
python run_trained_model.py --algo tqc --model model/v1/tqc.zip
python -m pytest -q
```

Use `--algo dqn|qrdqn|ppo|sac|tqc|crossq`. Training is headless (no display necessary), saves local development history, best checkpoint, final model, and replay buffer for resuming off-policy learning. Use `--resume` in the same run directory only after a fully finished run. This continues weights and replay but does not restore all RNG states or exact original learning-rate/exploration scheduling. Set `--headless` when evaluating from a terminal without graphics. Training/testing are local; no W&B or remote monitoring is initialized.

The old `model/dqn_rl_car1.zip`, `callback/best_model.zip`, and `setup/requirements.txt` are historical artifacts. They used incompatible v0 states/actions and should **not** be loaded into sd-v1. The old monitor data is retained for comparison, not evidence of valid v1 learning.

See [the verified benchmark and private checkpoint instructions](model/v1/README.md). The development-selected TQC achieved 20/20 held-out laps. Trained serialized policy files are delivered to the owner separately; copy the trusted checkpoint into model/v1 before using the inference command, or train it locally. Model checkpoint files use executable Python serialization; load only trusted checkpoints from this project.

## Original project image

![Original track](images/env_road.png)
