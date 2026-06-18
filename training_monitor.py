import matplotlib.pyplot as plt

episode_rewards = []

def store_reward(total_reward):
    episode_rewards.append(total_reward)


def plot_rewards():
    plt.figure()
    plt.plot(episode_rewards)
    plt.title("Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid()
    return plt