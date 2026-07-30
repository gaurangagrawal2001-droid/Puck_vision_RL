# Episode Lifecycle

> The current controller is a **learned PPO policy**, not a rule-based state
> machine — there are no explicit SEEK/AVOID/STUCK states in the running
> code. This document describes the Gymnasium episode lifecycle
> (`reset()` → repeated `step()` → `terminated`/`truncated`) that replaced
> it. The original finite-state-machine design (kept for historical
> reference in `PROJECT_REPORT.md`) is described at the bottom of this file.

## Episode Lifecycle

```
                          ┌───────────────────────┐
                          │        reset()        │
                          │                       │
                          │  Jitter position       │
                          │  (±8 cm) and heading    │
                          │  (±25°), zero motors,   │
                          │  return first obs      │
                          └───────────┬───────────┘
                                      │
                                      ▼
                          ┌───────────────────────┐
                          │         step()         │
                          │                       │
                          │  Apply action,         │
                          │  advance physics,      │
                          │  compute reward        │◄──────┐
                          └───┬───────┬───────┬───┘        │
                              │       │       │            │
                     collision│       │goal   │neither     │
                     detected │       │reached│(continue)  │
                              ▼       ▼       │            │
                    ┌──────────────┐ ┌──────────────┐      │
                    │ terminated   │ │ terminated   │      │
                    │ reward=-100  │ │ reward+=150  │      │
                    └──────┬───────┘ └──────┬───────┘      │
                           │                │              │
                           │  step_count >= MAX_STEPS ──────┼──► truncated=True
                           │                │              │
                           └────────┬───────┘              │
                                    │                       │
                          terminated or truncated?  ────────┘ No
                                    │ Yes
                                    ▼
                          back to reset() (inference mode loops forever;
                          training mode lets Stable-Baselines3 auto-reset)
```

## Episode End Conditions

### Collision (`terminated = True`, reward `-100`)
- **Condition**: any camera zone's (left/center/right) weighted intensity
  drops to or below `CRITICAL_COLLISION_THRESHOLD` (0.10) — the robot is
  physically touching or wedged against an obstacle.
- **Why terminate hard instead of just penalizing**: prevents the agent from
  "hugging" an obstacle to farm small proximity penalties instead of
  learning to avoid contact altogether.

### Goal reached (`terminated = True`, reward `+150`)
- **Condition**: `distance_to_goal < GOAL_TOLERANCE` (0.15 m).

### Step limit (`truncated = True`)
- **Condition**: `step_count >= MAX_STEPS` (1500 simulation steps).
- Distinguished from `terminated` per Gymnasium convention: truncation means
  the episode was cut off by a time limit, not by reaching a true terminal
  state.

### Continuing (neither flag set)
- The dense **progress reward**, **proximity penalty**, and **time penalty**
  are applied every step regardless of outcome — see
  `docs/algorithm_flow.md` for the exact formulas.

## Why No Explicit Avoidance States?

Because obstacle-avoidance behavior here is *learned*, not hand-coded, there
is no need for discrete states like `AVOID_TURN` / `AVOID_DRIVE`. The PPO
policy is trained to output whatever wheel velocities best balance
goal-progress reward against the proximity penalty at every step, for any
combination of left/center/right obstacle readings — the "avoidance
maneuver" emerges from training rather than being scripted.

---

## Predecessor FSM Design (historical reference only)

An earlier version of this project used the finite-state machine below
instead of a PPO policy. It is **not** part of the current codebase; kept
here only because `PROJECT_REPORT.md` documents it in detail.

```
                          ┌───────────────────────┐
                          │      SEEK_GOAL        │
                          │                       │
                          │  Drive toward goal    │
                          │  with proportional    │
                          │  heading correction   │
                          └───┬───────┬───────┬───┘
                              │       │       │
              center blocked  │       │       │  no progress
              & cooldown=0    │       │       │  in N steps
                              │       │       │
                              ▼       │       ▼
                  ┌───────────────┐   │   ┌───────────────┐
                  │  AVOID_TURN   │   │   │STUCK_RECOVERY │
                  │               │   │   │               │
                  │  Rotate away  │   │   │  Spin in      │
                  │  from obstacle│   │   │  place to     │
                  │  (15 steps)   │   │   │  break free   │
                  └───────┬───────┘   │   └───────┬───────┘
                          │           │           │
                   timer expires      │     timer expires
                          │           │           │
                          ▼           │           │
                  ┌───────────────┐   │           │
                  │  AVOID_DRIVE  │   │           │
                  │               │   │           │
                  │  Drive forward│   │           │
                  │  past obstacle│   │           │
                  │  (45 steps)   │   │           │
                  └───────┬───────┘   │           │
                          │           │           │
                   timer expires      │           │
                          │           │           │
                          └───────────┼───────────┘
                                      │
                               dist < TOLERANCE
                                      │
                                      ▼
                          ┌───────────────────────┐
                          │      ARRIVED          │
                          │                       │
                          │  Motors stopped       │
                          │  Print summary        │
                          │  Close CSV logger     │
                          └───────────────────────┘
```

See `PROJECT_REPORT.md` for full state descriptions of this predecessor
design (SEEK_GOAL, AVOID_TURN, AVOID_DRIVE, STUCK_RECOVERY, ARRIVED).
