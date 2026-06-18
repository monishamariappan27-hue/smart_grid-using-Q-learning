import numpy as np
import random

from environment import (
    GRID_SIZE,
    START,
    GOAL,
    OBSTACLES,
    GOAL_REWARD,
    OBSTACLE_REWARD,
    STEP_REWARD
)

from agent import ACTIONS, get_next_state
from training_monitor import store_reward, plot_rewards

# Hyperparameters
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.9
EPSILON = 0.1
EPISODES = 1000

# Q-table
q_table = np.zeros(
    (GRID_SIZE, GRID_SIZE, len(ACTIONS))
)


def get_reward(next_state):

    if next_state == GOAL:
        return GOAL_REWARD

    elif next_state in OBSTACLES:
        return OBSTACLE_REWARD

    else:
        return STEP_REWARD


def train():

    global q_table

    for episode in range(EPISODES):

        state = START
        total_reward = 0

        while state != GOAL:

            # Exploration vs Exploitation
            if random.uniform(0, 1) < EPSILON:
                action_index = random.randint(0, len(ACTIONS) - 1)
            else:
                action_index = np.argmax(q_table[state[0], state[1]])

            action = ACTIONS[action_index]

            next_state = get_next_state(state, action)

            reward = get_reward(next_state)
            total_reward += reward

            # Current Q
            current_q = q_table[state[0], state[1], action_index]

            # Max future Q
            max_future_q = np.max(q_table[next_state[0], next_state[1]])

            # Q-learning formula
            new_q = current_q + LEARNING_RATE * (
                reward + DISCOUNT_FACTOR * max_future_q - current_q
            )

            # Update Q-table
            q_table[state[0], state[1], action_index] = new_q

            state = next_state

        store_reward(total_reward)

        if episode % 100 == 0:
            print(f"Episode {episode} completed")


    print("Training Completed!")

    np.save("models/qtable.npy", q_table)

    print("Q-table saved!")

    plot_rewards().show()


if __name__ == "__main__":
    train()