# Vision-Based Autonomous Navigation of a Mobile Robot (Webots + PPO)

## Overview

This project implements **deep reinforcement learning (RL) based autonomous navigation** for a simulated **e-puck mobile robot** in the **Webots** robotics simulator. The robot learns to cross a 6×6 m arena to reach a fixed goal coordinate while avoiding static box obstacles, using a **continuous-control PPO agent** (Proximal Policy Optimization, via [Gymnasium](https://gymnasium.farama.org/) + [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)).

**Sensor roles:**
- **Camera (OpenCV)** — used to build a 3-zone (left/center/right) grayscale obstacle-proximity signal that feeds the RL agent's observations
- **GPS** — used for goal localization (robot position, distance to goal)
- **Compass** — used for heading estimation (robot orientation relative to the goal)

The agent observes `[left_obstacle, center_obstacle, right_obstacle, distance_to_goal, normalized_heading_error]` and outputs continuous `[left_wheel_speed, right_wheel_speed]` commands each simulation step. Reward shaping combines progress-toward-goal, an exponential obstacle-proximity penalty, a hard collision penalty/episode termination, a small time penalty, and a goal-arrival bonus.

A **pretrained model is included** (`ppo_epuck_nav_model.zip`), so you can run the simulation immediately without training anything yourself. Training from scratch is also supported via a config flag.

> A repository predecessor used a hand-tuned finite-state-machine (SEEK → AVOID_TURN → AVOID_DRIVE → ARRIVED) controller for the same task; see `PROJECT_REPORT.md` / `docs/` for that design. The controller currently in `controllers/vision_navigation_controller/` is the PPO-based version described above.

## Features

- Continuous-action PPO agent (Stable-Baselines3) controlling wheel velocities directly
- Custom `gymnasium.Env` wrapping the Webots `Supervisor` API, with domain randomization (position/heading jitter) on reset to avoid overfitting to one starting pose
- Vision-based obstacle proximity signal from grayscale camera zones
- GPS/Compass-based goal distance and heading-error computation
- Shaped reward function: progress reward, exponential proximity penalty, collision termination, goal bonus
- TensorBoard logging of training runs
- CSV telemetry logging to `results/navigation_log.csv`
- Multiple test worlds with different obstacle layouts

## Folder Structure

```
project-root/
├── controllers/
│   └── vision_navigation_controller/
│       └── vision_navigation_controller.py   # Gymnasium env + PPO train/inference entry point
├── worlds/
│   ├── vision_navigation.wbt                 # Default world (1 obstacle)
│   ├── vision_navigation_empty.wbt           # No obstacles
│   ├── vision_navigation_single_obstacle.wbt # Single centered obstacle
│   ├── vision_navigation_multiple_obstacles.wbt
│   ├── vision_navigation_narrow_gap.wbt
│   ├── vision_navigation_complex.wbt
│   └── vision_navigation_dense_obstacles.wbt # 13 mixed obstacles (demo world)
├── docs/
│   ├── architecture.md
│   ├── algorithm_flow.md
│   ├── state_machine.md
│   └── testing_plan.md
├── results/                    # CSV logs generated here
├── PROJECT_REPORT.md           # Full academic report (FSM predecessor design)
├── README.md                   # This file
└── requirements.txt
```

Generated at runtime (git-ignored, not part of the repo):
- `controllers/vision_navigation_controller/ppo_epuck_nav_model*.zip` — saved PPO model weights
- `controllers/vision_navigation_controller/ppo_tensorboard*/` — TensorBoard training logs
- `worlds/.*.wbproj` — Webots per-user scene/perspective cache

## Requirements

- **Webots** R2025a or compatible
- **Python** 3.10+
- Python packages (see `requirements.txt`):
  ```
  numpy
  opencv-python
  gymnasium>=0.29.1
  stable-baselines3>=2.3.2
  tensorboard
  ```

## Setup

1. Install Webots from [cyberbotics.com](https://cyberbotics.com).
2. Create and activate a Python virtual environment (recommended so Webots always uses a known, isolated interpreter):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```
3. Install Python dependencies into that environment:
   ```bash
   pip install -r requirements.txt
   ```
4. Point Webots at that interpreter:
   - **Tools → Preferences → General → Python command**
   - Enter the full path to the interpreter you just created, e.g. `...\venv\Scripts\python.exe` (Windows) or `.../venv/bin/python` (macOS/Linux).

## Running the Simulation (Inference — uses the pretrained model)

By default the controller runs in **inference mode** (`TRAIN_MODE = False` in `vision_navigation_controller.py`) and loads the included `ppo_epuck_nav_model.zip`.

1. Open Webots.
2. Go to **File → Open World** and select any world from `worlds/` (e.g. `vision_navigation_dense_obstacles.wbt` — 13-obstacle demo world). Each world's robot node is already configured with `supervisor TRUE` and points at the `vision_navigation_controller` controller.
3. Press the **Play** button.
4. The terminal will print:
   - `[RL] Gymnasium structural validation passed.` — the custom env passed Gymnasium's `check_env` sanity check
   - `[RL] Model loading for Inference verification...` followed by the model being loaded
   - Per-episode messages (`Collision/Box Hugging detected`, `Goal Reached successfully`, `Episode terminated. Cycling environment...`) as the robot repeatedly attempts the course
5. The robot will drive itself toward the goal, re-spawning with small random position/heading jitter each time an episode ends (collision, goal reached, or step limit reached).

### Running Different Test Worlds

| World File | Description |
|---|---|
| `vision_navigation.wbt` | Default — one obstacle between robot and goal |
| `vision_navigation_empty.wbt` | Empty arena — direct path to goal |
| `vision_navigation_single_obstacle.wbt` | One centered obstacle |
| `vision_navigation_multiple_obstacles.wbt` | 5 obstacles on the direct path |
| `vision_navigation_narrow_gap.wbt` | Two obstacles with a narrow gap |
| `vision_navigation_complex.wbt` | Dense obstacle layout |
| `vision_navigation_dense_obstacles.wbt` | **13 mixed obstacles — best for demo** |

## Training Your Own Model

The included model was trained for 50,000 timesteps in a single world. To retrain (e.g. after changing the reward function, goal coordinates, or world layout):

1. Open `controllers/vision_navigation_controller/vision_navigation_controller.py`.
2. Set `TRAIN_MODE = True` (near the top of the file, under "TRAINING ISOLATION SETTINGS"). Optionally change `MODEL_PATH` / `TENSORBOARD_DIR` if you don't want to overwrite the shipped model.
3. Open the target world in Webots and press **Play**. Training runs in real time inside the simulation (there is no headless/fast-forward mode configured here) — 50k steps will take a while.
4. You can stop training at any point with `Ctrl+C` in the terminal Webots is attached to; the model is saved on interrupt as well as on normal completion.
5. Set `TRAIN_MODE = False` again to switch back to inference and try out the newly trained model.
6. (Optional) Monitor training progress with TensorBoard while training runs:
   ```bash
   tensorboard --logdir controllers/vision_navigation_controller/ppo_tensorboard
   ```
   then open the printed `localhost` URL in a browser.

## Understanding the Reward Function

See `vision_navigation_controller.py` → `EpuckRLEnv.step()`:

- **Collision termination**: if any camera zone's obstacle reading drops to/below `CRITICAL_COLLISION_THRESHOLD` (robot is touching/wedged against an obstacle), the episode ends immediately with a `-100` penalty.
- **Progress reward**: `(previous_distance - current_distance) * 500` — rewards moving closer to the goal each step, penalizes moving away.
- **Proximity penalty**: an exponential penalty that grows sharply as the closest obstacle reading approaches the collision threshold, discouraging "obstacle hugging" well before an actual collision.
- **Time penalty**: a small constant `-0.05` per step, encouraging faster paths.
- **Goal bonus**: `+150` and episode termination once the robot is within `GOAL_TOLERANCE` (0.15 m) of the goal.

## CSV Results

Telemetry is saved to `results/navigation_log.csv`.

## Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: numpy / cv2 / gymnasium / stable_baselines3` | Ensure `pip install -r requirements.txt` was run with the same Python interpreter that Webots is configured to use (Tools → Preferences → General → Python command) |
| `[ERROR] Controller must be run as a Supervisor!` | Open the `.wbt` file's robot node and set the `supervisor` field to `TRUE` |
| `[ERROR] Target file ppo_epuck_nav_model.zip missing` | You're in inference mode (`TRAIN_MODE = False`) but no trained model exists at `MODEL_PATH`. Either restore the shipped `.zip`, or set `TRAIN_MODE = True` to train one |
| Robot doesn't move / simulation frozen | Check Webots is not paused; verify the controller name in the `.wbt` file matches `vision_navigation_controller` |
| Training seems to never converge / robot spins in place | This is expected early in training — PPO needs meaningful exploration time; consider increasing `total_timesteps` in the `model.learn(...)` call, or check the reward shaping constants |
| CSV file not created | Check write permissions; the `results/` folder must exist (create it if missing) |

## Project Notes

This is a **final-year BTech project** demonstrating hybrid sensor fusion (vision + absolute localization) combined with deep reinforcement learning for autonomous mobile robot navigation in simulation. `PROJECT_REPORT.md` documents the project's original hand-tuned finite-state-machine approach in detail; the codebase has since evolved to the PPO-based controller described above.
