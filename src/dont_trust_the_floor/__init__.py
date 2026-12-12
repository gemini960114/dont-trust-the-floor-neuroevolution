"""Neuroevolution AI for Don't Trust The Floor."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from .game_env import NUM_LEVELS
from .neuroevolution import NeuroevolutionTrainer
from .visualizer import play_champion, run_live_evolution


def train_headless(
    generations: int = 80,
    pop_size: int = 80,
    seed: int = 42,
    out_dir: str | Path = "models",
) -> int:
    """Evolve a champion neural network for each of the 5 levels headlessly."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    solved_levels = 0

    for lvl in range(NUM_LEVELS):
        trainer = NeuroevolutionTrainer(pop_size=pop_size, seed=seed + lvl)
        best_fit = -1.0
        best_net = trainer.population[0].clone()
        lvl_solved = False
        champ_path = out / f"level_{lvl + 1}_champ.npz"

        for gen in range(1, generations + 1):
            fitnesses, winners, best_idx = trainer.evaluate_level(lvl, max_frames=360)
            top_fit = float(fitnesses[best_idx])
            if top_fit > best_fit:
                best_fit = top_fit
                best_net = trainer.population[best_idx].clone()
                best_net.save(champ_path)

            if winners >= 1:
                print(
                    f"Level {lvl + 1}/5 | Solved at Gen {gen:2d} | "
                    f"Winners: {winners}/{pop_size} | Best Fit: {top_fit:7.1f} -> {champ_path}",
                    flush=True,
                )
                lvl_solved = True
                solved_levels += 1
                break

            if gen == 1 or gen % 20 == 0:
                print(
                    f"Level {lvl + 1}/5 | Gen {gen:3d} | Best Fit: {top_fit:7.1f} | Avg: {float(np.mean(fitnesses)):7.1f}",
                    flush=True,
                )

            trainer.evolve_generation(fitnesses)

        if not lvl_solved:
            print(f"Level {lvl + 1}/5 | Not solved in {generations} gens (Best Fit: {best_fit:7.1f})", flush=True)

    print(f"\nTraining complete: {solved_levels}/{NUM_LEVELS} levels solved!", flush=True)
    return 0 if solved_levels == NUM_LEVELS else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dont-trust-the-floor",
        description="Neuroevolution AI playing Don't Trust The Floor",
    )
    sub = parser.add_subparsers(dest="command")

    p_watch = sub.add_parser("watch", help="Watch live Neuroevolution in Pygame (default)")
    p_watch.add_argument("--pop-size", type=int, default=80)
    p_watch.add_argument("--save-dir", type=str, default="models")

    p_train = sub.add_parser("train", help="Train AI champions headlessly for all 5 levels")
    p_train.add_argument("--generations", type=int, default=80)
    p_train.add_argument("--pop-size", type=int, default=80)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--out", type=str, default="models")

    p_play = sub.add_parser("play", help="Watch the trained champion AI play all 5 levels")
    p_play.add_argument("--model", type=str, default="models")

    args = parser.parse_args()
    cmd = args.command or "watch"

    if cmd == "watch":
        run_live_evolution(pop_size=args.pop_size, save_dir=args.save_dir)
    elif cmd == "train":
        raise SystemExit(
            train_headless(
                generations=args.generations,
                pop_size=args.pop_size,
                seed=args.seed,
                out_dir=args.out,
            )
        )
    elif cmd == "play":
        play_champion(model_path=args.model)
