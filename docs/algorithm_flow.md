# Algorithm Flow

> Describes the current PPO/Gymnasium controller. See `docs/architecture.md`
> for the component-level view and `docs/state_machine.md` for the episode
> lifecycle / termination conditions.

## Inference Loop (`TRAIN_MODE = False`, default)

```
START
  │
  ▼
┌─────────────────────────────┐
│  Construct EpuckRLEnv       │
│  - Connect Supervisor       │
│  - Enable Camera/GPS/       │
│    Compass, arm motors      │
│  - Warmup step()            │
└──────────┬───────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  check_env(env)             │◄──── Gymnasium sanity check on
│                              │      obs/action space shapes
└──────────┬───────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  model = PPO.load(          │
│    MODEL_PATH, env=env)     │
└──────────┬───────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  obs, info = env.reset()    │◄─────────────────────────┐
└──────────┬───────────────────┘                          │
           │                                              │
           ▼                                              │
    ┌──────────────┐                                      │
    │  STEP LOOP   │◄───────────────────────────┐         │
    └──────┬───────┘                            │         │
           │                                    │         │
           ▼                                    │         │
┌─────────────────────────────┐                 │         │
│  action = model.predict(    │                 │         │
│    obs, deterministic=True) │                 │         │
└──────────┬───────────────────┘                 │         │
           │                                    │         │
           ▼                                    │         │
┌─────────────────────────────┐                 │         │
│  obs, reward, terminated,   │                 │         │
│  truncated, info =          │                 │         │
│    env.step(action)         │                 │         │
└──────────┬───────────────────┘                 │         │
           │                                    │         │
           ▼                                    │         │
┌─────────────────────────────┐   No            │         │
│  terminated or truncated?   │─────────────────┘         │
└──────────┬───────────────────┘                          │
           │ Yes                                         │
           ▼                                              │
┌─────────────────────────────┐                           │
│  Print "Episode terminated. │                           │
│  Cycling environment..."    │───────────────────────────┘
└─────────────────────────────┘
```

Episodes repeat forever in inference mode — there is no overall "done"
state; the robot keeps re-attempting the course (with fresh position/heading
jitter each time) until the simulation or controller process is stopped.

## Training Loop (`TRAIN_MODE = True`)

```
START
  │
  ▼
Construct EpuckRLEnv, check_env(env)
  │
  ▼
model = PPO("MlpPolicy", env, tensorboard_log=...)
  │
  ▼
model.learn(total_timesteps=50_000)   ◄── internally calls env.reset()/env.step()
  │                                       thousands of times, updating the
  │                                       policy network via PPO's clipped
  │                                       surrogate objective
  ▼
model.save(MODEL_PATH)  ── also triggered on Ctrl+C (KeyboardInterrupt)
```

## Observation Construction (`EpuckRLEnv._get_obs`)

```
GPS.getValues() ──► (x, y) position
Compass.getValues() ──► bearing = atan2(x, y)
                        goal_bearing = atan2(GOAL_Y - y, GOAL_X - x)
                        heading_error = normalize(goal_bearing - bearing) / π   → [-1, 1]
                        distance = hypot(GOAL_X - x, GOAL_Y - y)

Camera.getImage() (240×180, BGRA)
        │
        ▼
  Grayscale = mean(B, G, R) per pixel
        │
        ▼
  Apply weight mask:
    - Top 1/3 of image  → weight 0.4  (far / horizon objects matter less)
    - Bottom 2/3        → weight 1.0  (close objects matter most)
        │
        ▼
  Split into 3 vertical zones:
  ┌─────────┬──────────┬─────────┐
  │  LEFT   │  CENTER  │  RIGHT  │
  │ col 0   │ col W/3  │ col 2W/3│
  │ to W/3  │ to 2W/3  │ to W    │
  └─────────┴──────────┴─────────┘
        │
        ▼
  Weighted average grayscale intensity per zone
  (higher = more open space; lower = obstacle closer/darker)

Observation = [left_obs, center_obs, right_obs, distance, heading_error]
```

Note: unlike the predecessor FSM design, these zone intensities are **not**
thresholded here into a binary blocked/clear flag — they're passed directly
to the PPO policy as continuous features. Thresholding only happens inside
the reward function's collision check (see below).

## Reward Computation (`EpuckRLEnv.step`)

```
1. Scale action [-1, 1] → wheel velocities [-MAX_SPEED, MAX_SPEED], apply, step physics
2. Recompute observation
3. Collision check:
     if any(zone) <= CRITICAL_COLLISION_THRESHOLD (0.10):
         reward = -100.0, terminated = True   → return immediately
4. Progress reward:
     reward += (previous_distance - current_distance) * 500.0
5. Proximity penalty (only if closest zone < OBSTACLE_THRESHOLD):
     reward += -alpha * exp(-beta * (closest_obs - CRITICAL_COLLISION_THRESHOLD))
     (alpha=5.0, beta=8.0 — penalty grows sharply near the collision threshold)
6. Time penalty:
     reward -= 0.05
7. Goal bonus:
     if current_distance < GOAL_TOLERANCE (0.15 m):
         reward += 150.0, terminated = True
8. Truncation:
     if step_count >= MAX_STEPS (1500):
         truncated = True
```
