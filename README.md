Plaintext
## Frozen Lake Q-Learning

### 1. Project Overview
This project implements a Reinforcement Learning solution for the Frozen Lake environment using Q-Learning from first principles. No external RL libraries such as Gymnasium or Stable Baselines were used.

The goal is for an agent to learn how to navigate an 8×8 grid while avoiding holes (H) and reaching the goal state (G).

---

### 2. Environment Description
The environment consists of a grid with the following tile types:
* S: Start position
* F: Frozen tiles (safe)
* H: Holes (terminal failure)
* G: Goal (terminal success)

### State Representation
Each grid position is mapped dynamically using the formula:
State = (row × 8) + column

* Total States: 64 (for an 8×8 grid)

---

### 3. Action Space
The agent can choose from 4 discrete actions at each step:
* 0: Left (←)
* 1: Down (↓)
* 2: Right (→)
* 3: Up (↑)

---

### 4. Reward Structure
* Frozen tile (F): -0.01 (step penalty)
* Hole (H): -1.0
* Goal (G): +1.0

Note: The minor step penalty is crucial as it encourages the agent to find shorter, more efficient paths to the goal rather than wandering indefinitely.

---

### 5. Q-Learning Algorithm
The Q-table values are updated using the classic Bellman Optimality Equation:

Q(s,a) ← Q(s,a) + alpha * [ r + gamma * max_a'(Q(s',a')) - Q(s,a) ]

Where:
* alpha: Learning rate
* gamma: Discount factor
* r: Current reward received from the environment
* max_a'(Q(s',a')): Highest predicted Q-value for the next state

---

### 6. Exploration Strategy
The agent balances exploration and exploitation using an epsilon-greedy strategy:
* Explore: Chooses a completely random action with probability epsilon.
* Exploit: Selects the best known action according to the current Q-table with probability 1 - epsilon.

The value of epsilon decays after each episode to gradually transition the agent from heavy exploration to greedy exploitation.

---

### 7. Training Procedure
The agent is trained across 10,000 episodes. 

#### Hyperparameters:
* Learning Rate (alpha): 0.1
* Discount Factor (gamma): 0.99
* Initial Epsilon: 1.0
* Minimum Epsilon: 0.01
* Epsilon Decay Rate: 0.995
* Max Steps per Episode: 200

---

### 8. Results
Following the training phase, the agent consistently achieves:
* An improved overall success rate over successive generations.
* Stable convergence of the calculated Q-values.
* An optimized, efficient learned pathing policy.
#### Experimental Analysis
![Training Performance Comparison](results/experiment_rewards.jpg)
The best performance was observed with α = 0.1 and γ = 0.99 at a success rate of 96.1%.

#### Output Graphs
Visualizations mapping execution performance are automatically stored in the results/ folder:
#### 100-Episode Moving Average Reward
![Moving Average Reward](results/reward_moving_average.jpg)

#### Moving Success Rate
![Moving Success Rate](results/success_rate.jpg)

#### Epsilon Decay Schedule
![Epsilon Decay](results/epsilon_decay.jpg)

#### Cumulative Success Rate
![Cumulative Success Rate](results/cumulative_success_rate.jpg)

#### Reward Curve per Episode
![Raw Reward Curve](results/reward_curve.jpg)

---

### 9. Running the Project

#### Installation
Install the project dependencies using pip:
pip install -r requirements.txt

#### Execution
To train the agent and generate the analysis models:
python train.py

To evaluate the performance metrics of your saved model:
python evaluate.py

---

### 10. Project Structure
```text
frozen-lake-qlearning/
│
├── environment.py
├── agent.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
│
└── results/
```
---

### 11. Author Notes
This project was constructed entirely from scratch without wrapping reinforcement learning framework APIs. The core intent is to demonstrate a fundamental understanding of foundational tabular Q-Learning mechanics, exploration schedules, and reward-signal engineering patterns.