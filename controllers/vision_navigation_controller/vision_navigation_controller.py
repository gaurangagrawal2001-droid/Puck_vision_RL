"""
================================================================================
  Deep Reinforcement Learning (RL) Autonomous Navigation Controller
================================================================================
  This controller implements a continuous PPO agent via Gymnasium and
  Stable-Baselines3 to navigate an E-puck robot around static box obstacles.

  Usage:
    - This file is a Webots robot controller (not a standalone script). Set
      it as the `controller` field of the e-puck node in a .wbt world, with
      the robot's `supervisor` field set to TRUE, then press Play in Webots.
    - TRAIN_MODE = False (default): loads MODEL_PATH + ".zip" and runs it
      deterministically, looping episodes forever.
    - TRAIN_MODE = True: trains a new PPO policy from scratch and saves it
      to MODEL_PATH + ".zip" (also saved on Ctrl+C interrupt).
    - See README.md for full setup and usage instructions.
================================================================================
"""

import math
import os
import sys
import numpy as np
import cv2
from controller import Supervisor

try:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
except ImportError:
    print("[ERROR] Missing RL libraries. Please install them:")
    print("pip install gymnasium stable-baselines3[extra] opencv-python")
    sys.exit(1)

# ════════════════════════════════════════════════════════════════════════════════
#  HYPERPARAMETERS & CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

TIME_STEP           = 32       # Simulation timestep in ms
MAX_SPEED           = 6.27     # Maximum motor velocity (rad/s)
GOAL_X              = -2.0     # Target X coordinate in meters
GOAL_Y              = 0.0      # Target Y coordinate in meters
GOAL_TOLERANCE      = 0.15     # Arrival radius in meters
OBSTACLE_THRESHOLD  = 90.0     # Grayscale intensity below this = obstacle
MAX_STEPS           = 1500     # Max steps per episode before truncation

# ─── TRAINING ISOLATION SETTINGS ──────────────────────────────────────────────
TRAIN_MODE          = False                    # FLIPPED TO TRUE FOR TRAINING
MODEL_PATH          = "ppo_epuck_nav_model" # ISOLATED MODEL NAME
TENSORBOARD_DIR     = "./ppo_tensorboard/"  # ISOLATED LOG FOLDER
# ──────────────────────────────────────────────────────────────────────────────

# ════════════════════════════════════════════════════════════════════════════════
#  GYMNASIUM ENVIRONMENT WRAPPER
# ════════════════════════════════════════════════════════════════════════════════

class EpuckRLEnv(gym.Env):
    """Custom Gymnasium Environment wrapping the Webots Supervisor for the E-puck."""
    
    def __init__(self):
        """Connects to the running Webots simulation and enables all sensors/motors.

        Must be constructed from inside a Webots controller process (it uses the
        Supervisor API to read/reset the robot's own translation and rotation),
        which is why the robot node's `supervisor` field must be TRUE.
        """
        super(EpuckRLEnv, self).__init__()

        # Initialize Webots Supervisor
        self.supervisor = Supervisor()
        self.robot_node = self.supervisor.getSelf()
        if self.robot_node is None:
            print("[ERROR] Controller must be run as a Supervisor! Set supervisor=TRUE in .wbt")
            sys.exit(1)

        self.trans_field = self.robot_node.getField("translation")
        self.rot_field = self.robot_node.getField("rotation")
        
        # Store initial baseline positions for resetting
        self.initial_translation = list(self.trans_field.getSFVec3f())
        self.initial_rotation = list(self.rot_field.getSFRotation())

        # Initialize Devices
        self.camera = self.supervisor.getDevice("camera")
        self.camera.enable(TIME_STEP)
        
        self.gps = self.supervisor.getDevice("gps")
        self.gps.enable(TIME_STEP)
        
        self.compass = self.supervisor.getDevice("compass")
        self.compass.enable(TIME_STEP)
        
        self.left_motor = self.supervisor.getDevice("left wheel motor")
        self.right_motor = self.supervisor.getDevice("right wheel motor")
        for m in (self.left_motor, self.right_motor):
            m.setPosition(float('inf'))
            m.setVelocity(0.0)

        self.CAM_W = self.camera.getWidth()
        self.CAM_H = self.camera.getHeight()

        # Action Space: [left_speed, right_speed] mapped symmetrically from -1.0 to 1.0
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        # Explicitly bound the Observation Space to maximize policy training efficiency
        # Order: [left_obs, center_obs, right_obs, distance, normalized_heading_error]
        low_bounds = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        high_bounds = np.array([255.0, 255.0, 255.0, 10.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low_bounds, high=high_bounds, dtype=np.float32)

        self.step_count = 0
        self.previous_distance = 0.0
        
        # Warmup step to populate sensor registers
        self.supervisor.step(TIME_STEP)

    def reset(self, seed=None, options=None):
        """Resets the simulation with spatial randomization to prevent overfitting."""
        super().reset(seed=seed)
        
        # Introduce translation jitter (+/- 8cm) so the agent learns rules, not map coordinates
        jitter_x = np.random.uniform(-0.08, 0.08)
        jitter_y = np.random.uniform(-0.08, 0.08)
        
        new_trans = [
            self.initial_translation[0] + jitter_x,
            self.initial_translation[1] + jitter_y,
            self.initial_translation[2]
        ]
        
        # Introduce rotation jitter around the vertical Z-axis (+/- 25 degrees)
        jitter_angle = np.random.uniform(-0.43, 0.43)
        new_rot = [
            self.initial_rotation[0],
            self.initial_rotation[1],
            self.initial_rotation[2],
            self.initial_rotation[3] + jitter_angle
        ]
        
        # Force states directly into the Webots physics tree
        self.trans_field.setSFVec3f(new_trans)
        self.rot_field.setSFRotation(new_rot)
        self.robot_node.resetPhysics()
        
        # Fully arrest motor inertia
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)
        
        self.step_count = 0
        
        # Double step ensures Webots pipeline clears out legacy sensor data frames
        self.supervisor.step(TIME_STEP)
        self.supervisor.step(TIME_STEP)
        
        obs, info = self._get_obs()
        self.previous_distance = obs[3]
        
        return obs, info

    def step(self, action):
        """Applies velocity vectors, runs physics step, evaluates balanced rewards."""
        # 1. Action Scaling Map: [-1.0, 1.0] -> [-MAX_SPEED, MAX_SPEED]
        lv = float(np.clip(action[0], -1.0, 1.0) * MAX_SPEED)
        rv = float(np.clip(action[1], -1.0, 1.0) * MAX_SPEED)
        self.left_motor.setVelocity(lv)
        self.right_motor.setVelocity(rv)
        
        # 2. Advance Physics Engine
        if self.supervisor.step(TIME_STEP) == -1:
            sys.exit(0)
            
        self.step_count += 1

        # 3. Pull Current Observations
        obs, info = self._get_obs()
        left_obs, center_obs, right_obs, current_distance, heading_error = obs

        # 4. Balanced Economy Reward Calculus
        reward = 0.0
        terminated = False
        truncated = False

        # -------------------------------------------------------------------------
        # STRATEGY 1: HARD TERMINATION (Anti-Box-Hugging Guardrail)
        # -------------------------------------------------------------------------
        CRITICAL_COLLISION_THRESHOLD = 0.10  # Distance where robot is physically touching/wedged
        
        is_colliding = (center_obs <= CRITICAL_COLLISION_THRESHOLD or 
                        left_obs <= CRITICAL_COLLISION_THRESHOLD or 
                        right_obs <= CRITICAL_COLLISION_THRESHOLD)

        if is_colliding:
            reward = -100.0  # Heavy penalty for zeroing out clearance
            terminated = True
            print(f"[RL ENV] Collision/Box Hugging detected! Terminating episode at step {self.step_count}.")
            
            # Save state and return early to prevent progress reward farming on a crash
            self.previous_distance = current_distance
            return obs, float(reward), terminated, truncated, info

        # -------------------------------------------------------------------------
        # STRATEGY 2: EXPONENTIAL PROXIMITY FIELD (The Buffer Zone)
        # -------------------------------------------------------------------------
        # Dense Reward: Distance progress toward the target
        progress = self.previous_distance - current_distance
        reward += progress * 500.0  

        # Find closest obstacle reading to shape a continuous avoidance field
        closest_obs = min(left_obs, center_obs, right_obs)
        
        if closest_obs < OBSTACLE_THRESHOLD:
            # alpha: Max penalty scale right before a crash
            # beta: Controls the slope (higher value = steeper penalty curve closer to the object)
            alpha = 5.0  
            beta = 8.0   
            
            # As closest_obs approaches CRITICAL_COLLISION_THRESHOLD, this penalty approaches -alpha
            proximity_penalty = -alpha * np.exp(-beta * (closest_obs - CRITICAL_COLLISION_THRESHOLD))
            reward += proximity_penalty

        # Tiny time degradation penalty to enforce fast paths
        reward -= 0.05

        # Sparse Bonus: Reaching Goal
        if current_distance < GOAL_TOLERANCE:
            reward += 150.0
            terminated = True
            print(f"[RL ENV] Goal Reached successfully in {self.step_count} steps!")

        # Hard Truncation Barrier
        if self.step_count >= MAX_STEPS:
            truncated = True

        self.previous_distance = current_distance

        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        """Captures hardware state and aggregates pixel metrics into a clean vector."""
        # -- Spatial Telemetry --
        gps_vals = self.gps.getValues()
        rx, ry = float(gps_vals[0]), float(gps_vals[1])
        
        compass_vals = self.compass.getValues()
        bearing = math.atan2(compass_vals[0], compass_vals[1])
        goal_bear = math.atan2(GOAL_Y - ry, GOAL_X - rx)
        
        # Symmetrical Heading Error Normalization -> [-1.0, 1.0]
        herr = goal_bear - bearing
        while herr > math.pi: herr -= 2.0 * math.pi
        while herr <= -math.pi: herr += 2.0 * math.pi
        norm_herr = float(herr / math.pi)
        
        distance = math.hypot(GOAL_X - rx, GOAL_Y - ry)

        # -- Camera Array Filtering --
        raw = self.camera.getImage()
        img = np.frombuffer(raw, dtype=np.uint8).reshape((self.CAM_H, self.CAM_W, 4))
        gray = np.mean(img[:, :, :3], axis=2).astype(np.float32)

        # Geometric Pixel Mask (Weights close objects higher than far horizons)
        wt = np.ones((self.CAM_H, self.CAM_W), dtype=np.float32)
        wt[: self.CAM_H // 3, :] = 0.4

        # Discretize camera plane into 3 directional scanning blocks
        third = self.CAM_W // 3
        left_obs = float(np.average(gray[:, :third], weights=wt[:, :third]))
        center_obs = float(np.average(gray[:, third:2*third], weights=wt[:, third:2*third]))
        right_obs = float(np.average(gray[:, 2*third:], weights=wt[:, 2*third:]))

        obs = np.array([left_obs, center_obs, right_obs, distance, norm_herr], dtype=np.float32)
        
        info = {
            "x": rx, "y": ry,
            "distance": distance,
            "heading_error": herr
        }
        return obs, info

# ════════════════════════════════════════════════════════════════════════════════
#  MAIN RUNTIME EXECUTION
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    env = EpuckRLEnv()

    # Integrity Check Wrapper
    check_env(env)
    print("[RL] Gymnasium structural validation passed.")

    if TRAIN_MODE:
        print("[RL] Commencing PPO Policy Optimization...")
        # MLP policy handles numerical arrays flawlessly - log directory isolated
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=TENSORBOARD_DIR)
        
        try:
            # 50k steps is a great baseline for vector observation navigation
            model.learn(total_timesteps=50_000)
            model.save(MODEL_PATH)
            print(f"[RL] Training sequence finished. Model locked: {MODEL_PATH}.zip")
        except KeyboardInterrupt:
            print("\n[RL] Execution halted manually. Saving current neural weights checkpoint...")
            model.save(MODEL_PATH)
            sys.exit(0)
    else:
        print("[RL] Model loading for Inference verification...")
        if not os.path.exists(MODEL_PATH + ".zip"):
            print(f"[ERROR] Target file {MODEL_PATH}.zip missing. Complete training step first.")
            sys.exit(1)
            
        model = PPO.load(MODEL_PATH, env=env)
        
        obs, info = env.reset()
        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                print("[RL] Episode terminated. Cycling environment...")
                obs, info = env.reset()