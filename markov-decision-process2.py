import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt


GAMMA = 0.9


def run_machine_maintenance(steps: int = 30):
    # States: 0=Good, 1=Worn, 2=Fail
    transition = {
        "run": np.array(
            [
                [0.8, 0.2, 0.0],  # Good
                [0.0, 0.6, 0.4],  # Worn
                [0.0, 0.0, 1.0],  # Fail
            ]
        ),
        "maintain": np.array(
            [
                [1.0, 0.0, 0.0],  # Good
                [0.7, 0.3, 0.0],  # Worn
                [0.9, 0.1, 0.0],  # Fail repaired
            ]
        ),
    }

    reward = {
        "run": np.array([8.0, 6.0, -20.0]),
        "maintain": np.array([-3.0, -3.0, -5.0]),
    }

    states = ["Good", "Worn", "Fail"]
    actions = ["run", "maintain"]
    values = np.zeros(3)
    value_snapshots = []

    for _ in range(steps):
        new_values = np.zeros(3)
        for s in range(3):
            q_values = []
            for a in actions:
                q = reward[a][s] + GAMMA * transition[a][s].dot(values)
                q_values.append(q)
            new_values[s] = max(q_values)
        values = new_values
        value_snapshots.append(values.copy())

    policy = []
    for s in range(3):
        run_q = reward["run"][s] + GAMMA * transition["run"][s].dot(values)
        maintain_q = reward["maintain"][s] + GAMMA * transition["maintain"][s].dot(values)
        policy.append("run" if run_q >= maintain_q else "maintain")

    snapshots = np.array(value_snapshots)
    return states, snapshots, policy


def plot_results(states, snapshots, policy):
    plt.figure(figsize=(9, 4))
    for i, state in enumerate(states):
        plt.plot(snapshots[:, i], label=f"{state} value")

    plt.title("MDP: Machine Maintenance State Values")
    plt.xlabel("Iteration")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("Optimal policy by state:")
    for state, action in zip(states, policy):
        print(f"- {state}: {action}")


if __name__ == "__main__":
    st, snap, pol = run_machine_maintenance()
    plot_results(st, snap, pol)
