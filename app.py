
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random
import time
import os

from environment import GRID_SIZE, OBSTACLES
from agent import ACTIONS, get_next_state

st.set_page_config(page_title="Smart Grid RL Dashboard", layout="wide")

MODEL_PATH = "models/qtable.npy"

st.markdown("# 🚦 Smart Grid Navigation Intelligence System")
st.caption("Reinforcement Learning Powered Route Optimization")

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run qlearning.py first.")
    st.stop()

q_table = np.load(MODEL_PATH)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Grid Size", f"{GRID_SIZE}x{GRID_SIZE}")
col2.metric("Actions", len(ACTIONS))
col3.metric("Obstacles", len(OBSTACLES))
col4.metric("Status", "Ready")

st.sidebar.header("⚙ Navigation Settings")

start_row = st.sidebar.number_input("Start Row", 0, GRID_SIZE - 1, 0)
start_col = st.sidebar.number_input("Start Col", 0, GRID_SIZE - 1, 0)

goal_row = st.sidebar.number_input("Goal Row", 0, GRID_SIZE - 1, GRID_SIZE - 1)
goal_col = st.sidebar.number_input("Goal Col", 0, GRID_SIZE - 1, GRID_SIZE - 1)

start = (start_row, start_col)
goal = (goal_row, goal_col)

def find_path(start, goal):
    state = start
    path = [state]
    visited = set()
    max_steps = GRID_SIZE * GRID_SIZE * 2

    for _ in range(max_steps):
        if state == goal:
            break

        if state in visited:
            break

        visited.add(state)

        action_idx = np.argmax(q_table[state[0], state[1]])
        action = ACTIONS[action_idx]

        state = get_next_state(state, action)
        path.append(state)

    return path

def draw_grid(path=None):
    fig, ax = plt.subplots(figsize=(6,6))

    for i in range(GRID_SIZE + 1):
        ax.plot([0, GRID_SIZE], [i, i])
        ax.plot([i, i], [0, GRID_SIZE])

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            ax.text(c+0.5, GRID_SIZE-r-0.5, f"({r},{c})",
                    ha="center", va="center", fontsize=8)

    for o in OBSTACLES:
        ax.text(o[1]+0.5, GRID_SIZE-o[0]-0.5, "X",
                color="red", fontsize=14, ha="center")

    ax.text(start[1]+0.5, GRID_SIZE-start[0]-0.5, "S",
            color="green", fontsize=14, ha="center")

    ax.text(goal[1]+0.5, GRID_SIZE-goal[0]-0.5, "G",
            color="blue", fontsize=14, ha="center")

    if path:
        x = [p[1]+0.5 for p in path]
        y = [GRID_SIZE-p[0]-0.5 for p in path]
        ax.plot(x, y, marker="o")

    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(0, GRID_SIZE)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    return fig

tab1, tab2, tab3, tab4 = st.tabs(
    ["🗺 Grid World", "🔥 Heatmap", "📊 Q-Table Insights", "📄 Report"]
)

path = find_path(start, goal)

with tab1:
    st.subheader("Grid Navigation")
    if st.button("▶ Run Agent"):
        placeholder = st.empty()
        animated = []
        for step in path:
            animated.append(step)
            placeholder.pyplot(draw_grid(animated))
            time.sleep(0.2)

    st.pyplot(draw_grid(path))

    st.write("Path:", path)
    st.metric("Path Length", len(path))

with tab2:
    visit = np.zeros((GRID_SIZE, GRID_SIZE))
    for p in path:
        visit[p[0], p[1]] += 1

    fig, ax = plt.subplots()
    im = ax.imshow(visit)
    plt.colorbar(im)
    ax.set_title("Visited State Heatmap")
    st.pyplot(fig)

with tab3:
    row = st.selectbox("Row", list(range(GRID_SIZE)))
    col = st.selectbox("Column", list(range(GRID_SIZE)))

    vals = q_table[row, col]

    df = pd.DataFrame({
        "Action": ACTIONS,
        "Q Value": vals
    })

    st.dataframe(df, use_container_width=True)

    fig, ax = plt.subplots()
    ax.bar(ACTIONS, vals)
    ax.set_title(f"Q Values for ({row},{col})")
    st.pyplot(fig)

with tab4:
    report = f"""
Smart Grid RL Report

Start: {start}
Goal: {goal}

Path:
{path}

Path Length:
{len(path)}
"""

    st.download_button(
        "⬇ Download Report",
        report,
        file_name="smart_grid_report.txt"
    )

    st.text(report)

st.sidebar.button("🎲 Random Scenario")
