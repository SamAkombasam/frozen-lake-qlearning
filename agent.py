import numpy as np
import random


# Developing the Q-Learning Algorithm to estimate the optimal action-value function

class QLearningAgent:

    def __init__(
        self,
        state_size,
        action_size,
        alpha,
        gamma,
        epsilon,
        epsilon_decay,
        epsilon_min
    ):

        self.state_size = state_size
        self.action_size = action_size

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.q_table = np.zeros(
            (state_size, action_size)
        )

# Function to enable the agent choose actions
    def choose_action(self, state):

        if random.random() < self.epsilon:

            return random.randint(
                0,
                self.action_size - 1
            )

        return np.argmax(
            self.q_table[state]
        )

# Function for learning by the Agent
    def learn(
        self,
        state,
        action,
        reward,
        next_state
    ):

        old_value = self.q_table[state, action]

        best_future = np.max(
            self.q_table[next_state]
        )

        self.q_table[state, action] = (
            old_value
            +
            self.alpha
            *
            (
                reward
                +
                self.gamma * best_future
                -
                old_value
            )
        )

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )