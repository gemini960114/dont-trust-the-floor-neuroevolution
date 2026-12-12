"""Pygame live visualization for Neuroevolution training and champion playback."""

from __future__ import annotations

from pathlib import Path
import pygame
import numpy as np

from .game_env import GameEnv, HEIGHT, NUM_LEVELS, WIDTH
from .neuroevolution import NeuralNet, NeuroevolutionTrainer

HUD_HEIGHT = 76
WIN_W = WIDTH
WIN_H = HEIGHT + HUD_HEIGHT

BG_CANVAS = (254, 243, 199)
BG_HUD = (17, 24, 39)
PLAT_BODY = (146, 64, 14)
PLAT_TOP = (180, 83, 9)
SPIKE_COLOR = (220, 38, 38)
GOAL_POLE = (17, 24, 39)
GOAL_FLAG = (16, 185, 129)
TEXT_LIGHT = (249, 250, 251)
TEXT_GOLD = (253, 224, 71)
TEXT_MUTED = (156, 163, 175)


def _draw_env_world(surface: pygame.Surface, env: GameEnv, y_offset: int = HUD_HEIGHT) -> None:
    """Draw platforms, ceiling, spikes, and goal flag for a single environment."""
    pygame.draw.rect(surface, BG_CANVAS, (0, y_offset, WIDTH, HEIGHT))

    for plat in env.platforms:
        if plat.dropped:
            continue
        pygame.draw.rect(surface, PLAT_BODY, (plat.x, y_offset + plat.y, plat.w, plat.h))
        pygame.draw.rect(surface, PLAT_TOP, (plat.x, y_offset + plat.y, plat.w, 6))

    if env.level == 3:
        ceil_h = max(0, int(env.ceiling_y + 24))
        if ceil_h > 0:
            pygame.draw.rect(surface, SPIKE_COLOR, (0, y_offset, WIDTH, ceil_h))

    for s in env.spikes:
        if s.hidden:
            continue
        cnt = max(1, int(s.w // 14))
        sw = s.w / cnt
        for i in range(cnt):
            pts = [
                (s.x + i * sw, y_offset + s.y + s.h),
                (s.x + i * sw + sw / 2, y_offset + s.y),
                (s.x + (i + 1) * sw, y_offset + s.y + s.h),
            ]
            pygame.draw.polygon(surface, SPIKE_COLOR, pts)

    g = env.goal
    pygame.draw.rect(surface, GOAL_POLE, (g.x + 2, y_offset + g.y, 4, g.h))
    flag_pts = [
        (g.x + 6, y_offset + g.y),
        (g.x + 28, y_offset + g.y + 10),
        (g.x + 6, y_offset + g.y + 20),
    ]
    pygame.draw.polygon(surface, GOAL_FLAG, flag_pts)


def _draw_player(
    surface: pygame.Surface,
    x: float,
    y: float,
    w: float,
    h: float,
    color: tuple[int, int, int],
    alpha: int = 255,
    y_offset: int = HUD_HEIGHT,
) -> None:
    if alpha < 255:
        box = pygame.Surface((int(w), int(h)), pygame.SRCALPHA)
        box.fill((*color, alpha))
        pygame.draw.rect(box, (255, 255, 255, alpha), (5, 6, 4, 5))
        pygame.draw.rect(box, (255, 255, 255, alpha), (15, 6, 4, 5))
        surface.blit(box, (x, y_offset + y))
    else:
        pygame.draw.rect(surface, color, (x, y_offset + y, w, h))
        pygame.draw.rect(surface, (255, 255, 255), (x + 5, y_offset + y + 6, 4, 5))
        pygame.draw.rect(surface, (255, 255, 255), (x + 15, y_offset + y + 6, 4, 5))


def run_live_evolution(pop_size: int = 80, save_dir: str | Path = "models") -> None:
    """Visualize Neuroevolution live across all 5 levels in Pygame."""
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Don't Trust The Floor — Neuroevolution AI")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16, bold=True)
    font_sm = pygame.font.SysFont("consolas", 13)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    trainer = NeuroevolutionTrainer(pop_size=pop_size)
    level = 0
    envs = [GameEnv(level=level) for _ in range(pop_size)]
    best_fitness = 0.0
    max_frames = 420
    sim_speed = 1
    paused = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    sim_speed = min(16, sim_speed * 2)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    sim_speed = max(1, sim_speed // 2)
                elif event.key == pygame.K_n:
                    level = (level + 1) % NUM_LEVELS
                    envs = [GameEnv(level=level) for _ in range(pop_size)]
                elif event.key == pygame.K_r:
                    trainer = NeuroevolutionTrainer(pop_size=pop_size)
                    envs = [GameEnv(level=level) for _ in range(pop_size)]
                    best_fitness = 0.0

        if not paused:
            for _ in range(sim_speed):
                alive_or_active = False
                for i, (net, env) in enumerate(zip(trainer.population, envs)):
                    if env.alive and not env.won and env.frames < max_frames:
                        alive_or_active = True
                        l, r, j = net.forward(env.get_observation())
                        env.step(l, r, j)

                if not alive_or_active:
                    fitnesses = np.array([e.compute_fitness() for e in envs], dtype=np.float32)
                    winners = sum(1 for e in envs if e.won)
                    best_idx = int(np.argmax(fitnesses))
                    best_fitness = float(fitnesses[best_idx])

                    if winners >= 1:
                        trainer.population[best_idx].save(save_path / f"level_{level + 1}_champ.npz")
                        if level < NUM_LEVELS - 1:
                            level += 1
                            best_fitness = 0.0
                            # Keep some diversity when moving to the next level
                            trainer.evolve_generation(fitnesses)
                            envs = [GameEnv(level=level) for _ in range(pop_size)]
                            break

                    trainer.evolve_generation(fitnesses)
                    envs = [GameEnv(level=level) for _ in range(pop_size)]

        # Render using the furthest-along living environment as the background world
        best_live_idx = max(range(pop_size), key=lambda idx: envs[idx].compute_fitness())
        _draw_env_world(screen, envs[best_live_idx])

        alive_count = 0
        for i, env in enumerate(envs):
            if not env.alive:
                continue
            alive_count += 1
            if i != best_live_idx:
                _draw_player(screen, env.player.x, env.player.y, env.player.w, env.player.h, (59, 130, 246), alpha=95)

        lead = envs[best_live_idx]
        if lead.alive:
            _draw_player(screen, lead.player.x, lead.player.y, lead.player.w, lead.player.h, (17, 24, 39), alpha=255)

        # HUD
        pygame.draw.rect(screen, BG_HUD, (0, 0, WIN_W, HUD_HEIGHT))
        line1 = (
            f"Level {level + 1}/{NUM_LEVELS}  |  Gen: {trainer.generation}  |  "
            f"Alive: {alive_count}/{pop_size}  |  Best Fit: {best_fitness:.0f}"
        )
        line2 = f"Speed: {sim_speed}x  |  [Space] Pause  [+/-] Speed  [N] Next Level  [R] Reset"
        screen.blit(font.render(line1, True, TEXT_GOLD), (16, 14))
        screen.blit(font_sm.render(line2, True, TEXT_MUTED), (16, 44))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def _load_level_net(model_path: str | Path, level: int) -> NeuralNet:
    p = Path(model_path)
    if p.is_dir():
        return NeuralNet.load(p / f"level_{level + 1}_champ.npz")
    return NeuralNet.load(p)


def play_champion(model_path: str | Path = "models") -> None:
    """Watch trained champion neural network(s) play through all 5 levels."""
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Don't Trust The Floor — Trained AI Playback")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16, bold=True)
    font_sm = pygame.font.SysFont("consolas", 13)

    level = 0
    net = _load_level_net(model_path, level)
    env = GameEnv(level=level)
    running = True
    pause_frames = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                level = 0
                net = _load_level_net(model_path, level)
                env = GameEnv(level=level)

        if pause_frames > 0:
            pause_frames -= 1
            if pause_frames == 0:
                level = (level + 1) % NUM_LEVELS
                net = _load_level_net(model_path, level)
                env = GameEnv(level=level)
        else:
            l, r, j = net.forward(env.get_observation())
            alive, won = env.step(l, r, j)
            if won:
                pause_frames = 45
            elif not alive or env.frames > 600:
                env.reset(level)

        _draw_env_world(screen, env)
        _draw_player(screen, env.player.x, env.player.y, env.player.w, env.player.h, (17, 24, 39))

        pygame.draw.rect(screen, BG_HUD, (0, 0, WIN_W, HUD_HEIGHT))
        status = "CLEARED!" if env.won else ("DEAD" if not env.alive else "PLAYING")
        line1 = f"AI Champion Playback  |  Level {level + 1}/{NUM_LEVELS}  |  Frame: {env.frames}  |  {status}"
        line2 = f"Model: {model_path}  |  [R] Restart from Level 1"
        screen.blit(font.render(line1, True, TEXT_LIGHT), (16, 14))
        screen.blit(font_sm.render(line2, True, TEXT_MUTED), (16, 44))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
