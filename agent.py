from environment import GRID_SIZE

ACTIONS = [
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT"
]

def get_next_state(state, action):
    
    row, col = state

    if action == "UP":
        row = max(row - 1, 0)

    elif action == "DOWN":
        row = min(row + 1, GRID_SIZE - 1)

    elif action == "LEFT":
        col = max(col - 1, 0)

    elif action == "RIGHT":
        col = min(col + 1, GRID_SIZE - 1)

    return (row, col)