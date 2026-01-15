import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

"""
Define Maze, Start and Goal
- Maze is rpresented as a 2D NumPy array.
- Zero values are safe paths; ones are obstacles the agent must avoid.
- Start and Goal define the positions where the agent begins and wher it aims to reach.
"""

maze = np.array([
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 0, 1, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
    [1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
    [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 1, 0, 0, 1],
    [1, 1, 1, 0, 1, 1, 1, 1, 0, 0]
])

start = (0, 0)
goal = (9, 9)

"""
Define RL parameters and Q-table
- num_episodes      Number of times the agent will attempt to navigate the maye
- alpha             Learning rate that controls how much new information overrides old information
- gamma             Discount factor giving more weight to immediate rewards
- epsilon           Probability of exploration; starts higher to explore more initially
- Rewards are set to penalize hitting obstacles, reward reaching the goal and slightly penalize each step to find shortest paths.
- actions           define possible moves: left, right, up, down
- Q                 is the Q table initialized to zero; it stores expected rewards for each state-action pair
"""
num_episodes = 5000
alpha = 0.1
gamma = 0.9
epsilon = 0.5

reward_fire = -10
reward_goal = 50
reward_step = -1

actions = [(0, -1), (0, 1), (-1, 0), (1, 0)]

Q = np.zeros( maze.shape + ( len(actions), ) )

"""
Maze validity and ACTION Selection
- is_valid: ensures agent can only move inside the maze and avoids obstacles
- choose_action: implements exploration (random action) vs exploitation (best learned action) strategy
"""

def is_valid(pos):
    r,c = pos
    if r < 0 or r >= maze.shape[0]: # out of maze
        return False
    if c < 0 or c >= maze.shape[1]: # out of maze
        return False
    if maze[r, c] == 1: # obstacle in maze
        return False
    return True # valid point

def choose_action(state):
    if np.random.random() < epsilon: # explore
        return np.random.randint(len(actions))
    else: # exploit
        return np.argmax(Q[state])

"""
TRAIN Agent with Q-Learning Algorithm
update Q-table using the Q-Learning update rule:
Q(s, a) = Q(s, a) + alpha * [r + gamma * max in a' Q(s', a') - Q(s, a)]
where:
s - current state (agent's position in maze)
a - action taken at state s (e.g. move left, right, up, down)
r - reward received after taking action a
s' - next state after performing action a
alpha - learning rate
gamma - discount factor fpr future rewards

This formula updates the Q-value based on the current reward and the best future Q-value possible from the next state
"""
rewards_all_episodes = []

for episode in range(num_episodes):
    state = start
    total_rewards = 0
    done = False

    while not done:
        action_index = choose_action(state)
        action = actions[action_index]

        next_state = (state[0] + action[0], state[1] + action[1])

        if not is_valid(next_state):
            reward = reward_fire
            done = True
        elif next_state == goal:
            reward = reward_goal
            done = True
        else:
            reward = reward_step
        
        old_value = Q[state][action_index]
        next_max = np.max(Q[next_state]) if is_valid(next_state) else 0

        Q[state][action_index] = old_value + alpha * (reward + gamma * next_max - old_value)

        state = next_state
        total_rewards += reward

    epsilon = max(0.01, epsilon * 0.995)
    rewards_all_episodes.append(total_rewards)

"""
Extract optimal path after training
"""
def get_optima_path(Q, start, goal, actions, maze, max_steps = 200):
    path = [start]
    state = start
    visited = set()

    for _ in range(max_steps):
        if state == goal:
            break
        visited.add(state)

        best_action = None
        best_value = -float('inf')

        for idx, move in enumerate(actions):
            next_state = (state[0] + move[0], state[1] + move[1])

            if ( 0 <= next_state[0] < maze.shape[0] and 
                 0 <= next_state[1] < maze.shape[1] and
                  maze[next_state] == 0 and next_state not in visited ):
                if Q[state][idx] > best_value:
                    best_value = Q[state][idx]
                    best_action = idx

        if best_action is None:
            break

        move = actions[best_action]
        state = (state[0] + move[0], state[1] + move[1])
        path.append(state)

    return path

optimal_path = get_optima_path(Q, start, goal, actions, maze)

"""
Visualise maze, path, start, goal
"""
def plot_maze_with_path(path):
    cmap = ListedColormap(['#eef8ea', '#a8c79c'])

    plt.figure(figsize=(8, 8))
    plt.imshow(maze, cmap=cmap)

    plt.scatter(start[1], start[0], marker='o', color='#81c784', edgecolors='black',
                s=200, label='Start (Robot)', zorder=5)
    plt.scatter(goal[1], goal[0], marker='*', color='#388e3c', edgecolors='black',
                s=300, label='Goal (Diamond)', zorder=5)

    rows, cols = zip(*path)
    plt.plot(cols, rows, color='#60b37a', linewidth=4,
             label='Learned Path', zorder=4)

    plt.title('Reinforcement Learning: Maze Navigation')
    plt.gca().invert_yaxis()
    plt.xticks(range(maze.shape[1]))
    plt.yticks(range(maze.shape[0]))
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_maze_with_path(optimal_path)

"""
Plot rewards per Training
"""
def plot_rewards(rewards):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards)
    plt.title('Total Rewards per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    plt.show()

plot_rewards(rewards_all_episodes)
