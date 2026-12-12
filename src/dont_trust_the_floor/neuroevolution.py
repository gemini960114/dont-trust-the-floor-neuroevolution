"""Neuroevolution (Genetic Algorithm + Feedforward Neural Network) for Don't Trust The Floor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .game_env import GameEnv, NUM_LEVELS

INPUT_SIZE = 16
HIDDEN1_SIZE = 24
HIDDEN2_SIZE = 12
OUTPUT_SIZE = 3  # [left, right, jump]


class NeuralNet:
    """Compact NumPy MLP policy network."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / INPUT_SIZE), (INPUT_SIZE, HIDDEN1_SIZE)).astype(np.float32)
        self.b1 = np.zeros(HIDDEN1_SIZE, dtype=np.float32)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / HIDDEN1_SIZE), (HIDDEN1_SIZE, HIDDEN2_SIZE)).astype(np.float32)
        self.b2 = np.zeros(HIDDEN2_SIZE, dtype=np.float32)
        self.w3 = rng.normal(0.0, np.sqrt(2.0 / HIDDEN2_SIZE), (HIDDEN2_SIZE, OUTPUT_SIZE)).astype(np.float32)
        self.b3 = np.zeros(OUTPUT_SIZE, dtype=np.float32)

    def forward(self, obs: np.ndarray) -> tuple[bool, bool, bool]:
        h1 = np.tanh(obs @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        out = h2 @ self.w3 + self.b3
        return bool(out[0] > 0.0), bool(out[1] > 0.0), bool(out[2] > 0.0)

    def clone(self) -> NeuralNet:
        net = NeuralNet.__new__(NeuralNet)
        net.w1 = self.w1.copy()
        net.b1 = self.b1.copy()
        net.w2 = self.w2.copy()
        net.b2 = self.b2.copy()
        net.w3 = self.w3.copy()
        net.b3 = self.b3.copy()
        return net

    def _arrays(self) -> list[np.ndarray]:
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def mutate(self, rng: np.random.Generator, rate: float = 0.12, strength: float = 0.35) -> None:
        for arr in self._arrays():
            mask = rng.random(arr.shape) < rate
            noise = rng.normal(0.0, strength, arr.shape).astype(np.float32)
            arr += mask * noise

    @classmethod
    def crossover(cls, parent_a: NeuralNet, parent_b: NeuralNet, rng: np.random.Generator) -> NeuralNet:
        child = parent_a.clone()
        for ca, ba in zip(child._arrays(), parent_b._arrays()):
            mask = rng.random(ca.shape) < 0.5
            ca[mask] = ba[mask]
        return child

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=self.b3,
        )

    @classmethod
    def load(cls, path: str | Path) -> NeuralNet:
        data = np.load(path)
        net = cls.__new__(cls)
        net.w1 = data["w1"]
        net.b1 = data["b1"]
        net.w2 = data["w2"]
        net.b2 = data["b2"]
        net.w3 = data["w3"]
        net.b3 = data["b3"]
        return net


@dataclass
class GenerationStats:
    generation: int
    level: int
    best_fitness: float
    avg_fitness: float
    winners: int
    levels_cleared: int = 0


class NeuroevolutionTrainer:
    """Population-based neuroevolution trainer."""

    def __init__(
        self,
        pop_size: int = 80,
        elite_count: int = 6,
        mutation_rate: float = 0.14,
        mutation_strength: float = 0.38,
        seed: int | None = None,
    ) -> None:
        self.pop_size = pop_size
        self.elite_count = min(elite_count, pop_size)
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.rng = np.random.default_rng(seed)
        self.population: list[NeuralNet] = [NeuralNet(self.rng) for _ in range(pop_size)]
        self.generation = 1

    def _tournament_select(self, fitnesses: np.ndarray, k: int = 4) -> NeuralNet:
        idxs = self.rng.integers(0, len(self.population), size=k)
        best_idx = idxs[int(np.argmax(fitnesses[idxs]))]
        return self.population[best_idx]

    def evolve_generation(self, fitnesses: np.ndarray) -> None:
        """Create the next generation using elitism, tournament selection, crossover, and mutation."""
        order = np.argsort(fitnesses)[::-1]
        next_pop: list[NeuralNet] = [self.population[int(i)].clone() for i in order[: self.elite_count]]

        # Keep 10% fresh random immigrants to avoid local optima on troll traps
        immigrant_count = max(2, self.pop_size // 12)
        while len(next_pop) < self.pop_size - immigrant_count:
            pa = self._tournament_select(fitnesses)
            pb = self._tournament_select(fitnesses)
            child = NeuralNet.crossover(pa, pb, self.rng)
            child.mutate(self.rng, self.mutation_rate, self.mutation_strength)
            next_pop.append(child)

        while len(next_pop) < self.pop_size:
            next_pop.append(NeuralNet(self.rng))

        self.population = next_pop
        self.generation += 1

    def evaluate_level(self, level: int, max_frames: int = 480) -> tuple[np.ndarray, int, int]:
        """Evaluate all agents on a single level headlessly. Returns (fitnesses, winners, best_idx)."""
        fitnesses = np.zeros(self.pop_size, dtype=np.float32)
        winners = 0
        for i, net in enumerate(self.population):
            env = GameEnv(level=level)
            for _ in range(max_frames):
                left, right, jump = net.forward(env.get_observation())
                alive, won = env.step(left, right, jump)
                if not alive or won:
                    break
            if env.won:
                winners += 1
            fitnesses[i] = env.compute_fitness()
        best_idx = int(np.argmax(fitnesses))
        return fitnesses, winners, best_idx

    def evaluate_all_levels(self, max_frames: int = 320) -> tuple[np.ndarray, np.ndarray, int]:
        """Evaluate every agent across all 5 levels. Returns (total_fitnesses, cleared_counts, best_idx)."""
        total_fitnesses = np.zeros(self.pop_size, dtype=np.float32)
        cleared_counts = np.zeros(self.pop_size, dtype=np.int32)
        for i, net in enumerate(self.population):
            score = 0.0
            cleared = 0
            for lvl in range(NUM_LEVELS):
                env = GameEnv(level=lvl)
                last_x = env.player.x
                idle_frames = 0
                for _ in range(max_frames):
                    left, right, jump = net.forward(env.get_observation())
                    alive, won = env.step(left, right, jump)
                    if not alive or won:
                        break
                    if abs(env.player.x - last_x) < 0.25 and env.player.on_ground:
                        idle_frames += 1
                        if idle_frames > 45:
                            break
                    else:
                        idle_frames = 0
                        last_x = env.player.x
                score += env.compute_fitness()
                if env.won:
                    cleared += 1
            total_fitnesses[i] = score
            cleared_counts[i] = cleared
        best_idx = int(np.argmax(total_fitnesses))
        return total_fitnesses, cleared_counts, best_idx
