import numpy as np

from environment import FrozenLakeEnv

EPISODES = 100
MAX_STEPS = 200

env = FrozenLakeEnv()

q_table = np.load(
    "results/q_table.npy"
)

successes = 0
failures = 0

rewards = []

for episode in range(EPISODES):

    state = env.reset()

    total_reward = 0

    for step in range(MAX_STEPS):

        action = np.argmax(
            q_table[state]
        )

        next_state, reward, done = env.step(action)

        state = next_state

        total_reward += reward

        if done:
            break

    rewards.append(
        total_reward
    )

    if total_reward > 0:

        successes += 1

    else:

        failures += 1

success_rate = (
    successes /
    EPISODES
) * 100

average_reward = np.mean(
    rewards
)

print("\nEvaluation Results")
print("----------------------")
print(
    f"Success Rate: {success_rate:.2f}%"
)
print(
    f"Average Reward: {average_reward:.4f}"
)
print(
    f"Successful Runs: {successes}"
)
print(
    f"Failures: {failures}"
)