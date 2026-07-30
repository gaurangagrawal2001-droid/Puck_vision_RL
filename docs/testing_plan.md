# Testing Plan

> Updated for the current PPO/RL controller (inference mode, using the
> shipped `ppo_epuck_nav_model.zip`). Metrics that were specific to the old
> finite-state-machine controller (avoidance events, stuck recoveries) have
> been replaced with RL-relevant ones below.

## Test Environments

| # | Test Case | World File | Obstacle Layout | Expected Result |
|---|-----------|-----------|-----------------|-----------------|
| 1 | Empty Arena | `vision_navigation_empty.wbt` | No obstacles | Direct path to goal, no collisions |
| 2 | Single Obstacle | `vision_navigation_single_obstacle.wbt` | One box at (-1, 0) between robot and goal | Robot steers around it and reaches goal |
| 3 | Multiple Obstacles | `vision_navigation_multiple_obstacles.wbt` | 5 scattered boxes and cylinders | Robot navigates around all, reaches goal |
| 4 | Narrow Gap | `vision_navigation_narrow_gap.wbt` | Two boxes with a gap at (-1, ±0.25) | Robot may pass through gap or go around; tests precision — policy was not explicitly trained on this layout, so this is an out-of-distribution generalization test |
| 5 | Complex Layout | `vision_navigation_complex.wbt` | 8 obstacles in a dense arrangement | Robot finds a path through; may take longer / require multiple episode attempts |
| 6 | Default World | `vision_navigation.wbt` | Original obstacle layout | Baseline test, should reach goal reliably |
| 7 | **Dense Obstacles** | `vision_navigation_dense_obstacles.wbt` | **13 mixed obstacles (boxes, cylinders, tall blocks) placed on the direct path** | **This is the world the shipped model was trained on — best demo world, highest expected success rate** |

Since inference mode loops episodes forever (see `docs/state_machine.md`),
"testing" a world means letting it run for at least a handful of episodes
and observing the printed per-episode outcome, rather than a single pass/fail
run.

## Metrics to Record

For each test run, record (per episode, over at least 5 consecutive episodes):

| Metric | Description | Where to find it |
|--------|-------------|-------------------|
| Goal Reached | Yes / No | Terminal: `[RL ENV] Goal Reached successfully in N steps!` |
| Collision | Yes / No | Terminal: `[RL ENV] Collision/Box Hugging detected!` |
| Truncated (step limit) | Yes / No | No explicit print — inferred if neither goal nor collision message appears before `MAX_STEPS` (1500) is reached |
| Episode Length | Number of simulation steps taken | Count of `env.step()` calls this episode (or elapsed sim time / `TIME_STEP`) |
| Final Distance | Euclidean distance to goal at episode end (m) | `results/navigation_log.csv` (`distance_to_goal` column), last row of the episode |
| Runtime | Wall-clock time from episode start to end (sec) | Manual timing, or `time_sec` column deltas in the CSV |

## Result Template

| Test Case | Episodes Run | Goal Reached (n/N) | Collisions (n/N) | Avg Episode Length (steps) | Remarks |
|-----------|:---:|:---:|:---:|:---:|---------|
| Empty Arena | — | — | — | — | _Fill after testing_ |
| Single Obstacle | — | — | — | — | _Fill after testing_ |
| Multiple Obstacles | — | — | — | — | _Fill after testing_ |
| Narrow Gap | — | — | — | — | _Fill after testing_ |
| Complex Layout | — | — | — | — | _Fill after testing_ |
| Default World | — | — | — | — | _Fill after testing_ |
| **Dense Obstacles** | — | — | — | — | _Fill after testing_ |

## How to Run Tests

1. Open Webots.
2. Load the desired world file from `worlds/`.
3. Press **Play**; confirm the terminal prints `[RL] Gymnasium structural validation passed.` and `[RL] Model loading for Inference verification...` (see `README.md` if either fails).
4. Let the robot run for several episodes, noting each episode's outcome message (`Goal Reached successfully`, `Collision/Box Hugging detected`, or silent step-limit truncation) and step count.
5. Check `results/navigation_log.csv` for detailed per-step telemetry.
6. Fill in the result template above.

## Pass/Fail Criteria

- **Pass**: Robot reaches within 0.15 m of the goal (`GOAL_TOLERANCE`) in the majority of episodes for that world.
- **Partial Pass**: Robot reaches the goal in some episodes but collides or times out in others — expected on worlds the shipped model wasn't trained on (e.g. narrow gap, complex layout).
- **Fail**: Robot collides or times out (`MAX_STEPS` = 1500 steps) in most/all episodes on a world it should handle (e.g. the training world, `vision_navigation_dense_obstacles.wbt`).

## Note on Generalization

The shipped model was trained on a single world (`vision_navigation_dense_obstacles.wbt`) for 50,000 timesteps. Reduced performance on other worlds is expected and is itself useful data — it indicates whether the learned policy generalizes to unseen obstacle layouts or has overfit to training-world specifics. To get a fair baseline per world, consider training a separate model per layout (change `MODEL_PATH` before training — see `README.md` → "Training Your Own Model").
