import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt


GAMMA = 0.95
ACTION_SYMBOL = {0: "^", 1: "v", 2: "<", 3: ">"}


def build_gridworld():
    rows, cols = 4, 4
    terminal_states = {(0, 3): 1.0, (1, 3): -1.0}
    blocked_state = (1, 1)

    rewards = np.full((rows, cols), -0.04)
    for (r, c), reward in terminal_states.items():
        rewards[r, c] = reward

    return rows, cols, rewards, terminal_states, blocked_state


def next_state(r, c, action, rows, cols, blocked):
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    dr, dc = moves[action]
    nr, nc = r + dr, c + dc

    if nr < 0 or nr >= rows or nc < 0 or nc >= cols or (nr, nc) == blocked:
        return r, c
    return nr, nc


def value_iteration(theta: float = 1e-4, max_iter: int = 200):
    rows, cols, rewards, terminal, blocked = build_gridworld()
    values = np.zeros((rows, cols))
    history = []

    for _ in range(max_iter):
        delta = 0.0
        new_values = values.copy()

        for r in range(rows):
            for c in range(cols):
                if (r, c) in terminal or (r, c) == blocked:
                    continue
                action_values = []
                for action in range(4):
                    nr, nc = next_state(r, c, action, rows, cols, blocked)
                    action_values.append(rewards[nr, nc] + GAMMA * values[nr, nc])
                new_values[r, c] = max(action_values)
                delta = max(delta, abs(new_values[r, c] - values[r, c]))

        values = new_values
        history.append(delta)
        if delta < theta:
            break

    policy = np.full((rows, cols), " ", dtype=object)
    for r in range(rows):
        for c in range(cols):
            if (r, c) in terminal:
                policy[r, c] = "T"
            elif (r, c) == blocked:
                policy[r, c] = "#"
            else:
                action_values = []
                for action in range(4):
                    nr, nc = next_state(r, c, action, rows, cols, blocked)
                    action_values.append(rewards[nr, nc] + GAMMA * values[nr, nc])
                best_action = int(np.argmax(action_values))
                policy[r, c] = ACTION_SYMBOL[best_action]

    return values, policy, history


def visualize(values, policy, history):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(values, cmap="coolwarm")
    plt.title("State Values")
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            plt.text(c, r, f"{values[r,c]:.2f}\n{policy[r,c]}", ha="center", va="center")
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.subplot(1, 2, 2)
    plt.plot(history, color="tab:purple")
    plt.yscale("log")
    plt.title("Value Iteration Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Max delta (log scale)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    values_out, policy_out, convergence = value_iteration()
    print("Final policy:")
    print(policy_out)
    visualize(values_out, policy_out, convergence)
