import random
from dataclasses import dataclass

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt


TARGET = "INTELLIGENT SYSTEMS"
ALPHABET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class Candidate:
    genes: str
    fitness: int


def fitness_fn(genes: str) -> int:
    return sum(ch == target for ch, target in zip(genes, TARGET))


def random_candidate() -> Candidate:
    genes = "".join(random.choice(ALPHABET) for _ in TARGET)
    return Candidate(genes, fitness_fn(genes))


def mutate(genes: str, mutation_rate: float) -> str:
    chars = list(genes)
    for i, ch in enumerate(chars):
        if random.random() < mutation_rate:
            choices = [c for c in ALPHABET if c != ch]
            chars[i] = random.choice(choices)
    return "".join(chars)


def crossover(a: str, b: str) -> str:
    point = random.randint(1, len(TARGET) - 1)
    return a[:point] + b[point:]


def tournament(population: list[Candidate], k: int = 4) -> Candidate:
    return max(random.sample(population, k), key=lambda c: c.fitness)


def run_ga(pop_size: int = 200, generations: int = 300, mutation_rate: float = 0.03) -> None:
    population = [random_candidate() for _ in range(pop_size)]
    best_history: list[int] = []
    avg_history: list[float] = []

    for generation in range(generations):
        population.sort(key=lambda c: c.fitness, reverse=True)
        best = population[0]
        best_history.append(best.fitness)
        avg_history.append(sum(c.fitness for c in population) / pop_size)

        if generation % 20 == 0 or best.fitness == len(TARGET):
            print(f"Gen {generation:3d} | best={best.fitness:2d} | '{best.genes}'")

        if best.fitness == len(TARGET):
            print(f"\nTarget reached at generation {generation}.")
            break

        next_population = population[:10]
        while len(next_population) < pop_size:
            parent_a = tournament(population)
            parent_b = tournament(population)
            child_genes = crossover(parent_a.genes, parent_b.genes)
            child_genes = mutate(child_genes, mutation_rate)
            next_population.append(Candidate(child_genes, fitness_fn(child_genes)))

        population = next_population

    plt.figure(figsize=(8, 4))
    plt.plot(best_history, label="Best fitness")
    plt.plot(avg_history, label="Average fitness", alpha=0.8)
    plt.axhline(len(TARGET), linestyle="--", color="green", label="Target fitness")
    plt.title("Genetic Algorithm: String Matching")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (# matching characters)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    random.seed(7)
    run_ga()
