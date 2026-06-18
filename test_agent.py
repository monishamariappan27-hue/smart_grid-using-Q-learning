import numpy as np

from environment import START, GOAL
from agent import ACTIONS, get_next_state

# Load trained Q-table
q_table = np.load("models/qtable.npy")

state = START
path = [state]

visited = set()

while state != GOAL:

    if state in visited:
        print("Loop detected!")
        break

    visited.add(state)

    action_index = np.argmax(
        q_table[state[0], state[1]]
    )

    action = ACTIONS[action_index]

    next_state = get_next_state(
        state,
        action
    )

    path.append(next_state)

    state = next_state

print("\nOptimal Path:\n")

for step in path:
    print(step)