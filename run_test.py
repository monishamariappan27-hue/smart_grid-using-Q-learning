import numpy as np

from environment import START, GOAL
from agent import ACTIONS, get_next_state
from visualization import plot_path

q_table = np.load("models/qtable.npy")

state = START

path = [state]

visited = set()

while state != GOAL:

    if state in visited:
        break

    visited.add(state)

    action_index = np.argmax(
        q_table[state[0], state[1]]
    )

    action = ACTIONS[action_index]

    state = get_next_state(
        state,
        action
    )

    path.append(state)

print(path)

plot_path(path)