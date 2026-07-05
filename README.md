# 🦖 Chrome Dino RL Agent - The DQN "Local Minimum" Case Study

> This repository is a dedicated Reinforcement Learning (RL) project exploring environment design, browser hooking, and Deep Q-Networks (DQN). Crucially, this specific build serves as a case study in **Local Minima**—the agent successfully masters early-game physics but mathematically caps out at a score of ~146 due to the limitations of standard DQN architectures in continuously scaling environments.

## Overview

This project trains an AI to play the iconic Google Chrome Dinosaur Game. We bypass standard, pre-packaged RL environments by building a custom `gymnasium` wrapper that uses `Playwright` to inject Python directly into a live V8 JavaScript engine. 

The AI extracts exact AABB hitboxes, vertical velocities, and game speeds in real-time from `chromedino.com` (used to bypass native `chrome://` CORS security walls) and feeds them into a Stable-Baselines3 DQN.

## Tech Stack
* **Python 3.9+**
* **Stable-Baselines3** (DQN Implementation)
* **Gymnasium** (Custom RL Environment architecture)
* **Playwright** (Live browser automation and state extraction)
* **NumPy** (Vector math and state processing)

---

## Step-by-Step Architecture

### Step 1: The Custom Environment (`dino_env.py`)
The foundation of the project is `LiveChromeDinoEnv`, a custom Gymnasium environment.
* **Live Browser Hooking:** Connects to Chrome's debug port (`9222`) to read the game's internal `Runner.instance_` variables natively.
* **Temporal Frame Skipping:** Pauses the Python script to allow the JavaScript engine to calculate exactly 3 discrete physics frames before the AI makes its next decision, aligning with standard Atari RL methodologies.
* **Strategic Action Masking:** * **Safe Zone:** Prevents button spamming if no obstacles are within 450 pixels.
  * **Anti-Suicide:** Prevents the AI from triggering a "Fast-Fall" while the Dino is moving upward ($V_y < 0$) in a jump arc, a critical fix that allowed the AI to experience successful jumps during early exploration.

### Step 2: Observation & Action Spaces
The AI reads raw mathematical vectors rather than processing pixels.
* **Observation Space `Box(6,)`:** `[currentSpeed, dino_Y, dino_Vy, obs_Distance, obs_Width, obs_Height]`
* **Action Space `Discrete(3)`:** `0` (Run/Release keys), `1` (Jump), `2` (Fast-Fall/Duck)

### Step 3: Training the Brain (`train_dino.py`)
We initialized a Deep Q-Network (DQN) with an `MlpPolicy`. The agent starts with 100% random exploration (`exploration_rate = 1.0`). By heavily penalizing crashes (`-10.0`) and rewarding survival (`+0.1`), the Bellman Equation slowly adjusted the network's internal weights until it formed a deterministic strategy for jumping over cacti.

---

## 🛑 The "Score 146" Local Minimum (Why it Capped)

This build is functionally complete, but it highlights a fundamental limitation of basic DQN architectures. The model consistently dies around a score of 146. Here is the mathematical breakdown of why:

1. **The Speed Blindspot:** The game starts at a baseline speed of 6.0. The DQN flawlessly memorized the exact pixel distance required to jump over a cactus at this speed.
2. **Failure to Generalize:** Around score 100-140, the game's `currentSpeed` variable ramps up significantly. 
3. **The Trap:** The DQN's architecture was not deep enough to dynamically correlate the rising `speed` integer with a shifted `obs_Distance` threshold. It kept trying to jump at the *exact same distance* it did at speed 6.0, resulting in late jumps and repeated crashes. 

*Note: Breaking past this specific ceiling requires transitioning to an Actor-Critic model like PPO (Proximal Policy Optimization) and implementing dynamic Observation Normalization to balance the scale between speed (6-13) and distance (0-800).*

---

## 🚀 How to Run the Project

### 1. Install Dependencies
```bash
pip install stable-baselines3 gymnasium playwright numpy
playwright install chromium
