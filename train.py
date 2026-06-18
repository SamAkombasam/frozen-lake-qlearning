
# Importing Libraries
import os
import numpy as np
import matplotlib.pyplot as plt


from environment import FrozenLakeEnv
from agent import QLearningAgent


def plot_moving_average(data, window, label, title, filename):
    """Helper function to calculate and plot moving averages cleanly."""
    # Using np.convolve
    weights = np.ones(window) / window
    moving_avg = np.convolve(data, weights, mode='valid')

    plt.figure(figsize=(10, 5))
    plt.plot(range(window - 1, len(data)), moving_avg)
    plt.xlabel("Episode")
    plt.ylabel(label)
    plt.title(title)
    plt.savefig(f"results/{filename}", dpi=300)
    plt.close()


def save_policy(env, agent):
    """Extracts and saves the learned policy to a text file."""
    symbols = {0: "←",
               1: "↓",
               2: "→",
               3: "↑"
               }

    with open("results/learned_policy.txt", "w", encoding="utf-8") as file:
        file.write("LEARNED POLICY\n\n")

        for row in range(8):
            line = ""
            for col in range(8):
                tile = env.grid[row][col]
                if tile == "H":
                    line += "H "
                elif tile == "G":
                    line += "G "
                else:
                    state = row * 8 + col
                    action = np.argmax(agent.q_table[state])
                    line += symbols[action] + " "
            file.write(line.strip() + "\n")
    print("Policy saved to results/learned_policy.txt")


def run_experiment(alpha, gamma, epsilon, epsilon_decay, epsilon_min, episodes=10000, max_steps=200,
                   save_artifacts=False):
    """Runs a single Q-learning training experiment loop."""
    env = FrozenLakeEnv()
    agent = QLearningAgent(
        state_size=env.num_states,
        action_size=env.num_actions,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min
    )

    episode_rewards = []
    epsilon_values = []
    success_history = []
    cumulative_success_rate = []
    success_count = 0

    print(f"\nStarting Experiment (Alpha={alpha}, Gamma={gamma})...")

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state)

            state = next_state
            total_reward += reward

            if done:
                break

        # Record metrics
        if total_reward > 0:
            success_count += 1
            success_history.append(1)
        else:
            success_history.append(0)

        episode_rewards.append(total_reward)
        epsilon_values.append(agent.epsilon)
        cumulative_success_rate.append(success_count / (episode + 1))

        agent.decay_epsilon()

        if (episode + 1) % 2000 == 0:
            print(f"Episode {episode + 1}/{episodes}")

    print(f"Training Complete. Successful Episodes: {success_count}")

    # This Saves details only if it is the primary baseline run
    if save_artifacts:
        np.save("results/q_table.npy", agent.q_table)
        save_policy(env, agent)

        # Plot Baseline Figures
        plot_moving_average(episode_rewards, 100, "Average Reward", "100-Episode Moving Average Reward",
                            "reward_moving_average.jpg")
        plot_moving_average(success_history, 100, "Success Rate", "Moving Success Rate", "success_rate.jpg")

        # Epsilon Decay Plot
        plt.figure(figsize=(10, 5))
        plt.plot(epsilon_values)
        plt.xlabel("Episode")
        plt.ylabel("Epsilon")
        plt.title("Epsilon Decay")
        plt.savefig("results/epsilon_decay.jpg", dpi=300)
        plt.close()

        # Cumulative Success Plot
        plt.figure(figsize=(10, 5))
        plt.plot(cumulative_success_rate)
        plt.xlabel("Episode")
        plt.ylabel("Cumulative Success Rate")
        plt.title("Overall Success Rate")
        plt.savefig("results/cumulative_success_rate.jpg", dpi=300)
        plt.close()

    return {
        'episode_rewards': episode_rewards,
        'epsilon_values': epsilon_values,
        'success_history': success_history,
        'success_count': success_count,
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    EPISODES = 10000

    # Running Experiment 1 (Baseline)
    results_1 = run_experiment(
        alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
        episodes=EPISODES, save_artifacts=True
    )

    # Running Experiment 2 (Higher α)
    results_2 = run_experiment(
        alpha=0.2, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
        episodes=EPISODES
    )

    # Running Experiment 3 (Lower γ)
    results_3 = run_experiment(
        alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
        episodes=EPISODES
    )

    # This Section Calculates The Final Success Rates For Each Experiment
    sr_1 = (results_1['success_count'] / EPISODES) * 100
    sr_2 = (results_2['success_count'] / EPISODES) * 100
    sr_3 = (results_3['success_count'] / EPISODES) * 100

    # Printing Terminal Summary
    print("\n" + "=" * 50)
    print("         FINAL HYPERPARAMETER SUMMARY         ")
    print("=" * 50)
    print(f"Experiment 1 (α=0.1, γ=0.99) -> Success Rate: {sr_1:.2f}%")
    print(f"Experiment 2 (α=0.2, γ=0.99) -> Success Rate: {sr_2:.2f}%")
    print(f"Experiment 3 (α=0.1, γ=0.95) -> Success Rate: {sr_3:.2f}%")
    print("=" * 50 + "\n")

    # Setting Comparative Plotting
    print("Generating comparative experiment chart...")
    plt.figure(figsize=(10, 5))

    window = 100
    weights = np.ones(window) / window

    # Plotting moving averages so you can see the success rate climb over time
    plt.plot(range(window - 1, EPISODES), np.convolve(results_1['episode_rewards'], weights, mode='valid'),
             label=f"Exp 1 (α=0.1, γ=0.99) Final: {sr_1:.1f}%")
    plt.plot(range(window - 1, EPISODES), np.convolve(results_2['episode_rewards'], weights, mode='valid'),
             label=f"Exp 2 (α=0.2, γ=0.99) Final: {sr_2:.1f}%")
    plt.plot(range(window - 1, EPISODES), np.convolve(results_3['episode_rewards'], weights, mode='valid'),
             label=f"Exp 3 (α=0.1, γ=0.95) Final: {sr_3:.1f}%")

    plt.xlabel("Episode")
    plt.ylabel("100-Episode Moving Avg Success Rate")
    plt.title("Training Performance Comparison")
    plt.legend()
    plt.savefig("results/experiment_rewards.jpg", dpi=300)
    plt.show()