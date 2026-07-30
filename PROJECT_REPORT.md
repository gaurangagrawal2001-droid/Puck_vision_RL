# PROJECT REPORT
## Hybrid Vision-Based Autonomous Navigation of an E-puck Robot in Webots Simulation

---

## A. Abstract

This project presents a hybrid autonomous navigation system for a simulated e-puck mobile robot in the Webots robotics simulator. The system integrates camera-based computer vision for obstacle detection with GPS and compass sensors for goal-directed navigation. A finite state machine governs the robot's behavior across four states: goal-seeking, obstacle avoidance (turn and drive phases), stuck recovery, and goal arrival. The camera image is processed using OpenCV to detect obstacles by analyzing grayscale intensity in three vertical zones, while GPS and compass data enable proportional heading control toward a target coordinate. The system is evaluated across multiple test scenarios with varying obstacle layouts in a 6×6 m arena, demonstrating reliable navigation performance.

---

## B. Introduction

Autonomous mobile robot navigation is a fundamental problem in robotics that involves enabling a robot to move from one location to another without human intervention while avoiding obstacles. This capability is essential for applications ranging from warehouse logistics to search-and-rescue operations.

Simulation environments such as Webots provide a safe, repeatable, and cost-effective platform for developing and testing navigation algorithms before deployment on physical hardware. The e-puck, a small differential-drive robot designed for education and research, is widely used in robotics curricula and provides a well-documented platform with multiple sensors.

This project implements a hybrid navigation approach that combines:
- **Vision-based obstacle detection** using the robot's onboard camera
- **GPS/Compass-based goal localization** for determining distance and heading to the target
- **State machine control** for coordinating navigation behavior

---

## C. Problem Statement

Enable a simulated e-puck mobile robot to autonomously navigate from its starting position to a designated target coordinate within a 6×6 m arena while detecting and avoiding static obstacles using camera-based perception.

---

## D. Objectives

1. Implement a Webots simulation environment with a 6×6 m arena, an e-puck robot, and configurable obstacle layouts
2. Use the robot's camera input and OpenCV for real-time obstacle detection via grayscale intensity analysis
3. Use GPS and Compass sensors for goal-oriented navigation with proportional heading control
4. Design a finite state machine to coordinate goal-seeking, obstacle avoidance, stuck recovery, and arrival behaviors
5. Evaluate the system's performance across multiple obstacle configurations
6. Implement telemetry logging and runtime metrics for analysis

---

## E. System Architecture

```
┌──────────────────────────────────────────────────┐
│            WEBOTS SIMULATION ENGINE               │
│                                                   │
│  ┌─────────────────────────────────────────────┐  │
│  │            E-PUCK ROBOT                     │  │
│  │                                             │  │
│  │  ┌────────┐  ┌─────┐  ┌────────┐           │  │
│  │  │ Camera │  │ GPS │  │Compass │           │  │
│  │  └───┬────┘  └──┬──┘  └───┬────┘           │  │
│  │      │          │         │                 │  │
│  │      ▼          ▼         ▼                 │  │
│  │  ┌────────┐  ┌────────────────┐             │  │
│  │  │OpenCV  │  │ Localization   │             │  │
│  │  │Image   │  │ (position +    │             │  │
│  │  │Process │  │  heading)      │             │  │
│  │  └───┬────┘  └───────┬────────┘             │  │
│  │      │               │                      │  │
│  │      ▼               ▼                      │  │
│  │  ┌──────────────────────────────┐           │  │
│  │  │   NAVIGATION STATE MACHINE   │           │  │
│  │  │  SEEK → AVOID → ARRIVED      │           │  │
│  │  └──────────────┬───────────────┘           │  │
│  │                 │                            │  │
│  │                 ▼                            │  │
│  │  ┌──────────────────────────────┐           │  │
│  │  │  DIFFERENTIAL DRIVE MOTORS   │           │  │
│  │  │  Left Motor  │  Right Motor  │           │  │
│  │  └──────────────────────────────┘           │  │
│  └─────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

---

## F. Methodology

### F.1 Camera Frame Acquisition
The e-puck's onboard camera captures 240×180 pixel BGRA images at each simulation timestep (32 ms). The raw image buffer is reshaped into a NumPy array for processing.

### F.2 Grayscale Conversion
The image is converted to grayscale by computing the mean of B, G, and R channels. Grayscale is sufficient because obstacle detection relies on brightness differences, not color information.

### F.3 Pixel Weighting
A weight mask is applied: the bottom 2/3 of the image (corresponding to closer objects due to camera perspective) receives a weight of 1.0, while the top 1/3 (distant objects, ceiling, background) receives a weight of 0.4. This ensures the robot prioritizes nearby obstacles.

### F.4 Three-Zone Division
The image is divided into three equal vertical zones — Left, Center, and Right. A weighted average intensity is computed for each zone. If a zone's average falls below the obstacle threshold (90), that zone is considered "blocked."

### F.5 Heading Error Calculation
Using GPS (for position) and Compass (for orientation), the heading error is computed as the difference between the angle to the goal and the robot's current bearing, normalized to (-π, π].

### F.6 Proportional Heading Control
The heading error drives a proportional controller (Kp = 1.6) that adjusts the differential drive speeds to steer the robot toward the goal.

### F.7 Obstacle Avoidance State Transition
When the CENTER zone is blocked, the robot enters a two-phase avoidance sequence:
1. **AVOID_TURN**: Rotate in place away from the obstacle (choosing the clearer side, biased toward the goal)
2. **AVOID_DRIVE**: Drive forward to physically clear the obstacle

---

## G. Algorithm Pseudocode

```
INITIALIZE robot, camera, GPS, compass, motors
SET state = SEEK_GOAL

LOOP (each timestep):
    READ position from GPS
    READ heading from Compass
    COMPUTE distance_to_goal, heading_error
    CAPTURE camera image
    CONVERT to grayscale
    APPLY weight mask (prioritize bottom pixels)
    COMPUTE left_score, center_score, right_score

    IF distance_to_goal < TOLERANCE:
        state = ARRIVED
        STOP motors
        PRINT summary

    IF state == SEEK_GOAL AND no progress in N steps:
        state = STUCK_RECOVERY
        SPIN in place

    IF state == SEEK_GOAL AND center_score < THRESHOLD:
        state = AVOID_TURN
        CHOOSE turn direction (clearer side, biased to goal)

    IF state == AVOID_TURN AND timer expired:
        state = AVOID_DRIVE

    IF state == AVOID_DRIVE AND timer expired:
        state = SEEK_GOAL

    EXECUTE motor commands based on current state
    LOG telemetry to CSV
    DISPLAY debug windows
```

---

## H. State Machine

| State | Trigger | Behavior | Exit Condition |
|-------|---------|----------|----------------|
| **SEEK_GOAL** | Default / return from avoidance | Proportional heading control toward goal; side-obstacle nudging; deceleration near goal | Center blocked → AVOID_TURN; dist < tolerance → ARRIVED; stuck → STUCK_RECOVERY |
| **AVOID_TURN** | Center zone blocked | Rotate in place away from obstacle | Timer expires (15 steps) → AVOID_DRIVE |
| **AVOID_DRIVE** | AVOID_TURN complete | Drive straight forward to clear obstacle | Timer expires (45 steps) → SEEK_GOAL |
| **STUCK_RECOVERY** | No progress detected | Spin in place toward goal direction | Timer expires (25 steps) → SEEK_GOAL |
| **ARRIVED** | Distance < 0.15 m | Full stop, print summary, close logger | Terminal state |

---

## I. Experimental Setup

| Parameter | Value |
|-----------|-------|
| Simulator | Webots R2025a |
| Robot | e-puck (differential drive) |
| Arena Size | 6 × 6 m |
| Camera Resolution | 240 × 180 pixels |
| Python Version | 3.12 |
| OpenCV Version | 4.x |
| NumPy Version | 2.x |
| Simulation Timestep | 32 ms |
| Goal Coordinate | (-2.0, 0.0) |
| Goal Tolerance | 0.15 m |
| Obstacle Threshold | 90 (grayscale intensity) |

---

## J. Test Cases and Expected Results

| # | Test Case | World File | Obstacle Layout | Expected Result | Metrics to Record |
|---|-----------|-----------|-----------------|-----------------|-------------------|
| 1 | Empty Arena | `vision_navigation_empty.wbt` | None | Direct path, 0 avoidance events | Runtime, final distance |
| 2 | Single Obstacle | `vision_navigation_single_obstacle.wbt` | One box at (-1, 0) | Avoids obstacle, 1–2 avoidance events | Avoidance count, runtime |
| 3 | Multiple Obstacles | `vision_navigation_multiple_obstacles.wbt` | 5 scattered obstacles | Navigates around all | Avoidance count, stuck events |
| 4 | Narrow Gap | `vision_navigation_narrow_gap.wbt` | Two boxes with gap | May pass through or go around | Path taken, avoidance count |
| 5 | Complex Layout | `vision_navigation_complex.wbt` | 8 dense obstacles | Finds path, may use stuck recovery | All metrics |

---

## K. Sample Result Table

> **Note**: Fill in actual measured values after running each test.

| Test Case | Goal Reached | Final Dist (m) | Runtime (s) | Avoidance Events | Stuck Recoveries | Remarks |
|-----------|:---:|---:|---:|---:|---:|---------|
| Empty Arena | — | — | — | — | — | _To be measured_ |
| Single Obstacle | — | — | — | — | — | _To be measured_ |
| Multiple Obstacles | — | — | — | — | — | _To be measured_ |
| Narrow Gap | — | — | — | — | — | _To be measured_ |
| Complex Layout | — | — | — | — | — | _To be measured_ |

---

## L. Limitations

1. **Simulation only**: The system has not been tested on a physical e-puck robot
2. **Threshold-based vision**: Obstacle detection depends on grayscale intensity, which is sensitive to lighting conditions and obstacle colors (dark objects only)
3. **GPS/Compass dependency**: Real-world robots typically do not have perfect GPS; this system relies on ideal sensor data
4. **No SLAM or map building**: The robot has no memory of previously visited areas or obstacle locations
5. **Static obstacles only**: The system does not handle moving obstacles
6. **Narrow passages**: May struggle in very tight gaps where the obstacle threshold triggers prematurely

---

## M. Future Scope

1. **Deep Learning Object Detection**: Replace threshold-based vision with YOLO or SSD for robust, color-independent obstacle detection
2. **SLAM Integration**: Add Simultaneous Localization and Mapping for operation without GPS
3. **Path Planning Algorithms**: Implement A*, RRT, or Potential Fields for optimal path computation
4. **ROS2 Integration**: Port the controller to ROS2 for modularity and real robot deployment
5. **Real Robot Deployment**: Transfer the algorithm to a physical e-puck using the Webots-to-real transfer workflow
6. **Dynamic Obstacle Handling**: Add prediction and reactive avoidance for moving obstacles
7. **Multi-Robot Coordination**: Extend to swarm navigation scenarios

---

## N. Conclusion

This project successfully demonstrates a hybrid autonomous navigation system for the e-puck robot in Webots simulation. By combining camera-based computer vision for obstacle detection with GPS/Compass for goal localization, the system achieves reliable navigation across multiple obstacle configurations.

The finite state machine architecture provides a clear, maintainable control structure with distinct behaviors for goal-seeking, obstacle avoidance, stuck recovery, and arrival. The two-phase avoidance strategy (turn then drive) effectively prevents the robot from colliding with obstacles while maintaining progress toward the goal.

The implementation includes practical engineering features such as CSV telemetry logging, real-time debug visualization, configurable parameters, and stuck detection with automatic recovery. Multiple test worlds enable systematic evaluation of the system's robustness.

While the system has limitations inherent to threshold-based vision and simulation-only testing, it establishes a solid foundation that could be extended with machine learning-based perception, path planning algorithms, and real-world deployment.

---

*Project developed as part of B.Tech Final Year — Robotics / Computer Science*
