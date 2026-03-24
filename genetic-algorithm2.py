import random
from dataclasses import dataclass

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt


def objective(x: float) -> float:
    # Maximize a non-trivial function with multiple local optima.
    return x * (1 - x) * (abs((x - 0.45) * 8) + 0.25)


@dataclass
class Individual:
    x: float
    fitness: float


def make_individual() -> Individual:
    x = random.random()
    return Individual(x=x, fitness=objective(x))


def mutate(x: float, sigma: float) -> float:
    return min(1.0, max(0.0, x + random.gauss(0, sigma)))


def crossover(a: float, b: float) -> float:
    alpha = random.random()
    return alpha * a + (1 - alpha) * b


def run_ga(pop_size: int = 120, generations: int = 150, sigma: float = 0.05) -> None:
    population = [make_individual() for _ in range(pop_size)]
    best_fitness_history: list[float] = []
    best_x_history: list[float] = []

    for generation in range(generations):
        population.sort(key=lambda i: i.fitness, reverse=True)
        best = population[0]
        best_fitness_history.append(best.fitness)
        best_x_history.append(best.x)

        if generation % 20 == 0:
            print(f"Gen {generation:3d} | best x={best.x:.4f} | f(x)={best.fitness:.4f}")

        elites = population[:10]
        next_population = elites.copy()

        while len(next_population) < pop_size:
            p1, p2 = random.sample(population[:50], 2)
            child_x = crossover(p1.x, p2.x)
            child_x = mutate(child_x, sigma)
            next_population.append(Individual(x=child_x, fitness=objective(child_x)))

        population = next_population

    best = max(population, key=lambda i: i.fitness)
    print(f"\nFinal best: x={best.x:.4f}, f(x)={best.fitness:.4f}")

    x_space = [i / 300 for i in range(301)]
    y_space = [objective(x) for x in x_space]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(best_fitness_history, color="tab:blue")
    plt.title("Best Fitness per Generation")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")

    plt.subplot(1, 2, 2)
    plt.plot(x_space, y_space, label="Objective")
    plt.scatter(best_x_history[-1], best_fitness_history[-1], color="red", label="GA best")
    plt.title("Function Optimization")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    random.seed(11)
    run_ga()
