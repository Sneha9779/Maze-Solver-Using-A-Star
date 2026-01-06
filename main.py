import heapq
import matplotlib.pyplot as plt
import numpy as np

# Maze: 0 = path, 1 = wall
maze = np.array([
    [0,1,0,0,0,0,1,0,0,0],
    [0,1,0,1,1,0,1,0,1,0],
    [0,0,0,1,0,0,0,0,1,0],
    [1,1,0,1,0,1,1,0,1,0],
    [0,0,0,0,0,0,1,0,0,0],
    [0,1,1,1,1,0,1,1,1,0],
    [0,0,0,0,0,0,0,0,1,0],
    [0,1,1,1,1,1,1,0,1,0],
    [0,0,0,0,0,0,0,0,0,0],
    [1,1,1,1,1,1,0,1,1,0]
])

start = (0, 0)
goal = (9, 9)

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(maze, start, goal):
    rows, cols = maze.shape
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            neighbor = (current[0]+dx, current[1]+dy)

            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                if maze[neighbor] == 1:
                    continue

                temp_g = g_score[current] + 1
                if neighbor not in g_score or temp_g < g_score[neighbor]:
                    g_score[neighbor] = temp_g
                    f_score = temp_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))
                    came_from[neighbor] = current
    return None

path = astar(maze, start, goal)

plt.imshow(maze, cmap="gray")
if path:
    x, y = zip(*path)
    plt.plot(y, x, color='red', linewidth=2)

plt.scatter(start[1], start[0], color='green', s=100, label="Start")
plt.scatter(goal[1], goal[0], color='blue', s=100, label="Goal")
plt.legend()
plt.title("Maze Solver using A* Algorithm")
plt.show()