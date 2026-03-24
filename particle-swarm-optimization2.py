import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt


TARGET = np.array([8.0, 6.5])


def cost(points: np.ndarray) -> np.ndarray:
    # Distance-to-target objective.
    return np.linalg.norm(points - TARGET, axis=1)


def run_navigation_pso(n_particles: int = 25, n_iters: int = 90):
    rng = np.random.default_rng(123)
    dim = 2
    low, high = 0.0, 10.0

    pos = rng.uniform(low, high, size=(n_particles, dim))
    vel = rng.normal(0, 0.25, size=(n_particles, dim))
    pbest = pos.copy()
    pbest_cost = cost(pbest)
    g_idx = np.argmin(pbest_cost)
    gbest = pbest[g_idx].copy()
    gbest_cost = pbest_cost[g_idx]

    path = [gbest.copy()]

    for _ in range(n_iters):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        vel = 0.7 * vel + 1.4 * r1 * (pbest - pos) + 1.8 * r2 * (gbest - pos)
        pos = np.clip(pos + vel, low, high)

        c = cost(pos)
        improved = c < pbest_cost
        pbest[improved] = pos[improved]
        pbest_cost[improved] = c[improved]

        g_idx = np.argmin(pbest_cost)
        if pbest_cost[g_idx] < gbest_cost:
            gbest = pbest[g_idx].copy()
            gbest_cost = pbest_cost[g_idx]
        path.append(gbest.copy())

    return pos, gbest, gbest_cost, np.array(path)


def plot_navigation(final_particles, gbest, gbest_cost, path):
    plt.figure(figsize=(6, 6))
    plt.scatter(final_particles[:, 0], final_particles[:, 1], alpha=0.6, label="Particles")
    plt.scatter(TARGET[0], TARGET[1], color="green", s=120, marker="*", label="Target")
    plt.scatter(gbest[0], gbest[1], color="red", s=80, label="Best point")
    plt.plot(path[:, 0], path[:, 1], color="tab:orange", linewidth=2, label="Global-best path")
    plt.title(f"PSO Navigation Demo (final distance={gbest_cost:.4f})")
    plt.xlim(0, 10)
    plt.ylim(0, 10)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    particles, best_pos, best_dist, best_path = run_navigation_pso()
    print(f"Best position found: {best_pos}, distance={best_dist:.6f}")
    plot_navigation(particles, best_pos, best_dist, best_path)
