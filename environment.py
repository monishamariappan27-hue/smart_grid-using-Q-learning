GRID_SIZE = 5

START = (0,0)

GOAL = (4,4)

OBSTACLES = [
    (0,2),
    (1,1),
    (1,3),
    (3,0),
    (3,2)
]

# Rewards
GOAL_REWARD = 100
OBSTACLE_REWARD = -10
STEP_REWARD = -1