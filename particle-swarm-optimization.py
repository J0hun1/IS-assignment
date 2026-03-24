import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt


def sphere(x: np.ndarray) -> np.ndarray:
    return np.sum(x**2, axis=1)


def run_pso(
    n_particles: int = 35,
    n_iters: int = 120,
    inertia: float = 0.72,
    c1: float = 1.6,
    c2: float = 1.6,
):
    dim = 2
    low, high = -5.0, 5.0
    rng = np.random.default_rng(42)

    positions = rng.uniform(low, high, size=(n_particles, dim))
    velocities = rng.uniform(-1, 1, size=(n_particles, dim))
    personal_best = positions.copy()
    personal_best_scores = sphere(personal_best)
    g_idx = np.argmin(personal_best_scores)
    global_best = personal_best[g_idx].copy()
    global_best_score = personal_best_scores[g_idx]

    best_history = []

    for _ in range(n_iters):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        velocities = (
            inertia * velocities
            + c1 * r1 * (personal_best - positions)
            + c2 * r2 * (global_best - positions)
        )
        positions = np.clip(positions + velocities, low, high)

        scores = sphere(positions)
        improved = scores < personal_best_scores
        personal_best[improved] = positions[improved]
        personal_best_scores[improved] = scores[improved]

        g_idx = np.argmin(personal_best_scores)
        if personal_best_scores[g_idx] < global_best_score:
            global_best_score = personal_best_scores[g_idx]
            global_best = personal_best[g_idx].copy()

        best_history.append(global_best_score)

    return positions, global_best, global_best_score, best_history


def visualize(positions, global_best, best_score, history):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.scatter(positions[:, 0], positions[:, 1], alpha=0.6, label="Final particles")
    plt.scatter(global_best[0], global_best[1], color="red", label="Global best")
    plt.title(f"PSO Search Space (best={best_score:.5f})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history, color="tab:green")
    plt.yscale("log")
    plt.title("Global Best Fitness Over Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Sphere value (log scale)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    final_positions, gbest, gscore, fitness_history = run_pso()
    print(f"Global best position: {gbest}, score={gscore:.8f}")
    visualize(final_positions, gbest, gscore, fitness_history)
