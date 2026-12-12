"""Exact Python port of the Don't Trust The Floor HTML5 Canvas game physics."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

WIDTH = 720
HEIGHT = 380

GRAVITY = 0.52
MAX_FALL_SPEED = 12.0
MOVE_SPEED = 4.2
FRICTION = 0.72
JUMP_VEL = -9.6
COYOTE_FRAMES = 6
CEILING_SPEED = 0.36
NUM_LEVELS = 5


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float
    trap_drop: bool = False
    dropped: bool = False


@dataclass
class Spike:
    x: float
    y: float
    w: float
    h: float
    hidden: bool = False
    trigger_x: float = 0.0


@dataclass
class Goal:
    x: float
    y: float
    w: float = 26.0
    h: float = 36.0
    run_away: bool = False
    fake_win_trigger: bool = False


@dataclass
class Player:
    x: float = 46.0
    y: float = 260.0
    vx: float = 0.0
    vy: float = 0.0
    w: float = 24.0
    h: float = 24.0
    on_ground: bool = False
    coyote: int = 0


def rect_hit(ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


@dataclass
class GameEnv:
    """Single-level deterministic simulation matching index.html 1:1."""

    level: int = 0
    player: Player = field(default_factory=Player)
    platforms: list[Platform] = field(default_factory=list)
    spikes: list[Spike] = field(default_factory=list)
    goal: Goal = field(default_factory=lambda: Goal(520, 274))
    ceiling_y: float = -40.0
    inverted: bool = False
    flag_moved: bool = False
    wrapped: bool = False
    alive: bool = True
    won: bool = False
    frames: int = 0
    max_x: float = 46.0
    min_x: float = 46.0
    death_reason: str = ""

    def __post_init__(self) -> None:
        self.reset(self.level)

    def reset(self, level: int | None = None) -> None:
        if level is not None:
            self.level = level % NUM_LEVELS
        self.inverted = False
        self.flag_moved = False
        self.wrapped = False
        self.alive = True
        self.won = False
        self.frames = 0
        self.death_reason = ""
        self.ceiling_y = -40.0
        self.player = Player()
        self.max_x = self.player.x
        self.min_x = self.player.x
        self.spikes = []

        idx = self.level
        if idx == 0:
            self.platforms = [
                Platform(0, 310, 240, 70),
                Platform(240, 310, 120, 70, trap_drop=True, dropped=False),
                Platform(360, 310, 360, 70),
            ]
            self.goal = Goal(520, 274, run_away=True)
        elif idx == 1:
            self.platforms = [
                Platform(0, 310, 190, 70),
                Platform(250, 280, 140, 24),
                Platform(460, 310, 260, 70),
            ]
            self.spikes = [
                Spike(300, 280, 38, 16, hidden=True, trigger_x=255),
                Spike(540, 310, 42, 16, hidden=True, trigger_x=500),
            ]
            self.goal = Goal(650, 274)
        elif idx == 2:
            self.platforms = [
                Platform(0, 310, 210, 70),
                Platform(260, 285, 170, 24),
                Platform(490, 310, 230, 70),
            ]
            self.spikes = [Spike(330, 269, 28, 16, hidden=False)]
            self.goal = Goal(650, 274)
        elif idx == 3:
            self.ceiling_y = 0.0
            self.platforms = [
                Platform(0, 310, 720, 70),
                Platform(580, 180, 26, 130),
            ]
            self.goal = Goal(645, 274)
        else:
            self.platforms = [
                Platform(0, 310, 220, 70),
                Platform(290, 290, 120, 24, trap_drop=True, dropped=False),
                Platform(480, 310, 240, 70),
            ]
            self.goal = Goal(640, 274, fake_win_trigger=True)

    def step(self, left: bool, right: bool, jump: bool) -> tuple[bool, bool]:
        """Advance simulation by 1 frame. Returns (alive, won)."""
        if not self.alive or self.won:
            return self.alive, self.won

        self.frames += 1
        p = self.player

        # Level 3 sneaky control inversion past x > 215
        if self.level == 2 and p.x > 215 and not self.inverted:
            self.inverted = True

        go_l = right if self.inverted else left
        go_r = left if self.inverted else right
        if go_l:
            p.vx = -MOVE_SPEED
        elif go_r:
            p.vx = MOVE_SPEED
        else:
            p.vx *= FRICTION

        if p.on_ground:
            p.coyote = COYOTE_FRAMES
        elif p.coyote > 0:
            p.coyote -= 1

        if jump and p.coyote > 0:
            p.vy = JUMP_VEL
            p.on_ground = False
            p.coyote = 0

        p.vy = min(MAX_FALL_SPEED, p.vy + GRAVITY)
        p.x += p.vx

        # Level 4 secret wrap-around
        if self.level == 3:
            if p.x < -18:
                p.x = WIDTH - 30
                self.wrapped = True
            else:
                p.x = min(WIDTH - p.w, p.x)
        else:
            p.x = max(0.0, min(WIDTH - p.w, p.x))

        # Horizontal wall collisions
        for plat in self.platforms:
            if plat.dropped:
                continue
            if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vx > 0:
                    p.x = plat.x - p.w
                elif p.vx < 0:
                    p.x = plat.x + plat.w

        p.y += p.vy
        p.on_ground = False
        for plat in self.platforms:
            if plat.trap_drop and not plat.dropped and p.x + p.w > plat.x + 26 and p.x < plat.x + plat.w:
                plat.dropped = True
            if plat.dropped:
                continue
            if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vy > 0:
                    p.y = plat.y - p.h
                    p.vy = 0.0
                    p.on_ground = True
                elif p.vy < 0:
                    p.y = plat.y + plat.h
                    p.vy = 0.0

        # Level 1 runaway flag
        if self.goal.run_away and not self.flag_moved and p.x > 470:
            self.flag_moved = True
            self.goal.x = 668.0

        # Level 4 falling ceiling
        if self.level == 3:
            self.ceiling_y += CEILING_SPEED
            if p.y < self.ceiling_y + 24:
                self.alive = False
                self.death_reason = "ceiling"
                return False, False

        # Spikes trigger & collision
        for s in self.spikes:
            if s.hidden and p.x + p.w > s.trigger_x:
                s.hidden = False
                s.y -= 16.0
            if not s.hidden and rect_hit(p.x, p.y, p.w, p.h, s.x, s.y, s.w, s.h):
                self.alive = False
                self.death_reason = "spike"
                return False, False

        if p.y > HEIGHT + 20:
            self.alive = False
            self.death_reason = "fall"
            return False, False

        if rect_hit(p.x, p.y, p.w, p.h, self.goal.x, self.goal.y, self.goal.w, self.goal.h):
            self.won = True
            return True, True

        self.max_x = max(self.max_x, p.x)
        self.min_x = min(self.min_x, p.x)
        return True, False

    def _floor_probe(self, probe_x: float) -> float:
        """Return normalized floor height at probe_x (0.0 if pit/no floor)."""
        if probe_x < 0 or probe_x > WIDTH:
            return 0.0
        for plat in self.platforms:
            if plat.dropped:
                continue
            if plat.x <= probe_x <= plat.x + plat.w and plat.y >= self.player.y + self.player.h - 10:
                return (HEIGHT - plat.y) / HEIGHT
        return 0.0

    def _nearest_spike(self) -> tuple[float, float]:
        """Return normalized (dx, dy) to nearest visible spike, or (1.0, 1.0)."""
        px = self.player.x + self.player.w * 0.5
        py = self.player.y + self.player.h * 0.5
        best_dist = 1e9
        best_dx, best_dy = 1.0, 1.0
        for s in self.spikes:
            if s.hidden:
                continue
            sx = s.x + s.w * 0.5
            sy = s.y + s.h * 0.5
            d = abs(sx - px) + abs(sy - py)
            if d < best_dist:
                best_dist = d
                best_dx = (sx - px) / WIDTH
                best_dy = (sy - py) / HEIGHT
        return best_dx, best_dy

    def _wall_ahead(self) -> float:
        """Normalized distance to any tall blocking wall ahead, or 1.0."""
        px = self.player.x + self.player.w
        best = 1.0
        for plat in self.platforms:
            if plat.dropped:
                continue
            if plat.y < self.player.y + self.player.h and plat.y + plat.h > self.player.y:
                if plat.x >= px - 2:
                    best = min(best, (plat.x - px) / WIDTH)
        return best

    def get_observation(self) -> np.ndarray:
        """Return 16-dim normalized observation vector for the neural network."""
        p = self.player
        cx = p.x + p.w * 0.5
        spike_dx, spike_dy = self._nearest_spike()
        ceiling_dist = (p.y - (self.ceiling_y + 24.0)) / HEIGHT if self.level == 3 else 1.0

        obs = np.array(
            [
                p.x / WIDTH,
                p.y / HEIGHT,
                p.vx / MOVE_SPEED,
                p.vy / MAX_FALL_SPEED,
                1.0 if p.on_ground else 0.0,
                (self.goal.x - p.x) / WIDTH,
                (self.goal.y - p.y) / HEIGHT,
                1.0 if self.inverted else 0.0,
                ceiling_dist,
                self._wall_ahead(),
                spike_dx,
                spike_dy,
                self._floor_probe(cx - 20.0),
                self._floor_probe(cx + 18.0),
                self._floor_probe(cx + 48.0),
                self._floor_probe(cx + 84.0),
            ],
            dtype=np.float32,
        )
        return obs

    def compute_fitness(self) -> float:
        """Compute fitness score for neuroevolution."""
        p = self.player
        if self.level == 3:
            # Level 4: encourage walking off the left edge to wrap, then reaching goal
            if self.won:
                return 3000.0 + max(0, 600 - self.frames) * 2.0
            if self.wrapped:
                dist = abs(p.x - self.goal.x)
                return 1200.0 + max(0.0, 200.0 - dist) * 3.0
            # Before wrapping: reward moving left toward x = -18
            left_progress = max(0.0, 46.0 - self.min_x)
            return left_progress * 10.0 + (1.0 if self.alive else 0.0) * 5.0

        # Levels 1, 2, 3, 5
        if self.won:
            return 2500.0 + max(0, 600 - self.frames) * 2.0

        score = self.max_x * 2.5
        if self.flag_moved:
            score += 200.0
        if not self.alive:
            score -= 20.0
        return max(0.0, score)
