# System Architecture

> This document describes the current PPO/reinforcement-learning controller
> (`controllers/vision_navigation_controller/vision_navigation_controller.py`).
> The project originally used a hand-tuned finite-state machine instead of a
> learned policy — see the note at the bottom of this file.

## Overview

The system follows a **Sense → Observe (RL) → Act** pipeline: raw sensor
readings are reduced to a small observation vector, a PPO policy network
maps that vector to continuous wheel velocities, and the environment scores
each step with a shaped reward used during training.

```
┌────────────────────────────────────────────────────────────────┐
│                    WEBOTS SIMULATION ENGINE                     │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐│
│  │                 6×6 m Rectangle Arena                       ││
│  │                                                              ││
│  │   ┌────────────────────────────────────────────────────┐   ││
│  │   │              E-PUCK ROBOT (Supervisor)              │   ││
│  │   │                                                      │   ││
│  │   │  ┌────────┐   Grayscale + 3-zone weighted average   │   ││
│  │   │  │ Camera │──►  (left_obs, center_obs, right_obs)    │   ││
│  │   │  └────────┘                     │                    │   ││
│  │   │  ┌────────┐   position → distance to goal            │   ││
│  │   │  │  GPS   │──────────────────►  │                    │   ││
│  │   │  └────────┘                     │                    │   ││
│  │   │  ┌────────┐   bearing → normalized heading error      │   ││
│  │   │  │Compass │──────────────────►  │                    │   ││
│  │   │  └────────┘                     ▼                    │   ││
│  │   │              ┌─────────────────────────────────┐     │   ││
│  │   │              │  Observation vector (5 floats)  │     │   ││
│  │   │              │  [L, C, R, distance, heading]    │     │   ││
│  │   │              └────────────────┬────────────────┘     │   ││
│  │   │                               │                      │   ││
│  │   │                               ▼                      │   ││
│  │   │              ┌─────────────────────────────────┐     │   ││
│  │   │              │   PPO POLICY (Stable-Baselines3) │     │   ││
│  │   │              │   MlpPolicy, continuous actions   │     │   ││
│  │   │              └────────────────┬────────────────┘     │   ││
│  │   │                               │                      │   ││
│  │   │                               ▼                      │   ││
│  │   │              ┌─────────────────────────────────┐     │   ││
│  │   │              │ Left Motor   │   Right Motor     │     │   ││
│  │   │              │ velocity     │   velocity        │     │   ││
│  │   │              └─────────────────────────────────┘     │   ││
│  │   └──────────────────────────────────────────────────┘   ││
│  └──────────────────────────────────────────────────────────┘│
└────────────────────────────────────────────────────────────────┘
```

## Components

### `EpuckRLEnv` (Gymnasium environment)

A custom `gymnasium.Env` subclass wraps the Webots `Supervisor` API. It is
responsible for:
- Enabling/reading the camera, GPS, and compass devices
- Converting raw sensor data into the 5-value observation vector
- Applying the agent's `[left_speed, right_speed]` action to the wheel motors
- Randomizing the robot's position (±8 cm) and heading (±25°) on `reset()`, so
  the policy learns general obstacle-avoidance behavior rather than
  memorizing one starting pose
- Computing the shaped reward and termination/truncation flags each step
  (see `docs/algorithm_flow.md` for the reward breakdown)

### PPO Agent (Stable-Baselines3)

A `PPO("MlpPolicy", ...)` agent is trained against `EpuckRLEnv`. Its policy
network maps the 5-value observation directly to a 2-value continuous action
in `[-1.0, 1.0]`, which is then linearly scaled to `±MAX_SPEED` (6.27 rad/s)
per wheel. The trained weights are saved to / loaded from
`ppo_epuck_nav_model.zip`.

### Runtime modes

The bottom of `vision_navigation_controller.py` (`if __name__ == "__main__":`)
switches between two modes via the `TRAIN_MODE` flag:
- **Inference** (`TRAIN_MODE = False`, default): loads the saved model and
  runs it deterministically, looping episodes forever.
- **Training** (`TRAIN_MODE = True`): trains a new PPO policy for 50,000
  timesteps (`model.learn(...)`) and saves it, logging to TensorBoard.

## Sensor Roles

| Sensor | Purpose | Data Used |
|--------|---------|-----------|
| **Camera** | Obstacle proximity signal | Grayscale image → 3-zone weighted intensity (fed to the policy as raw floats, not thresholded) |
| **GPS** | Goal localization | Absolute (x, y) position → Euclidean distance to goal |
| **Compass** | Heading estimation | Robot's bearing (radians) → normalized heading error to goal |

## Key Design Decision

Unlike a rule-based controller, the camera's obstacle-zone intensities are
passed to the policy as continuous observations rather than being
thresholded into a binary "blocked/clear" signal — the PPO agent learns for
itself how to weigh proximity against goal-seeking, rather than following a
hand-coded avoidance rule. GPS and Compass remain the only source of
absolute goal localization.

## Predecessor Design (Deprecated)

An earlier version of this project used a hand-tuned finite-state machine
(SEEK → AVOID_TURN → AVOID_DRIVE → STUCK_RECOVERY → ARRIVED) driven by
thresholded camera zones instead of a learned policy. That design is
documented in `PROJECT_REPORT.md` for reference, but it is **not** what the
current `vision_navigation_controller.py` implements.
