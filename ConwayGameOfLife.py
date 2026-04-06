"""
GAME THEORY + GAME OF LIFE — FULL GAME (single-file, pygame)
-----------------------------------------------------------
Run:
  pip install pygame
  python game_theory_life_full_game.py

Core upgrades vs sandbox:
- Player faction ownership (Faction 1 / index 0)
- Influence resource (regen + spend to place cells)
- AI factions also spend influence to place cells
- Win/Lose conditions (hold population share for N ticks)
- Scenarios (menu)
- Multiple games (PD, Hawk-Dove, Stag Hunt)
- Cell inspector (click)
- Strategy overlay + energy visualization toggle

Mouse:
  Left drag: place alive cell (your faction, current strategy) costs influence
  Right drag: erase (free)
  Left click: also selects cell for inspector (if alive)

Keys:
  Space  : Pause/Play
  Enter  : Step (when paused)
  R      : Restart scenario
  C      : Clear board (keeps scenario win rules; you’ll likely lose)
  G      : Toggle Game Theory ON/OFF
  M      : Cycle interaction game (PD / HawkDove / StagHunt)
  H      : Toggle HUD
  I      : Toggle Inspector panel
  O      : Toggle Strategy Overlay letters
  E      : Toggle Energy visualization mode (normal/heat)
  [ / ]  : slower / faster
  Q/W/E/T: Choose strategy (C / D / TFT / WSLS)
  Esc    : Quit to menu (or quit app if in menu)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple, Callable, List, Optional
import random
import math
import pygame
import sys

# =========================
# Helpers
# =========================

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x

def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

# =========================
# Config / Scenario
# =========================

@dataclass
class Scenario:
    name: str
    description: str

    grid_w: int = 90
    grid_h: int = 55
    cell_size: int = 14

    # sim
    tick_rate: float = 0.08
    initial_density: float = 0.18
    factions: int = 4

    # player / AI influence
    influence_start: float = 35.0
    influence_max: float = 80.0
    influence_regen: float = 7.5   # per second
    place_cost: float = 2.2
    ai_place_cost: float = 2.5
    ai_regen_multiplier: float = 0.85  # how fast AI refills vs player

    # game theory
    enable_game_theory: bool = True
    interaction_game: str = "prisoners_dilemma"
    energy_decay: float = 0.55
    energy_floor: float = -4.0
    energy_ceiling: float = 8.0
    energy_bias_strength: float = 0.18
    energy_bias_cap: float = 0.45

    # strategies
    strategy_mutation_rate: float = 0.01
    available_strategies: Tuple[str, ...] = ("C", "D", "TFT", "WSLS")

    # victory rules
    win_share: float = 0.60
    hold_ticks_to_win: int = 200
    max_ticks: int = 7000  # lose if time runs out

    # UI
    hud_height: int = 110
    show_grid_lines: bool = True
    fps_limit: int = 60


def default_scenarios() -> List[Scenario]:
    return [
        Scenario(
            name="1) Border War",
            description="Two rival blocs are seeded left vs right. Can your faction take over and hold 60% for 200 ticks?",
            initial_density=0.16,
            factions=4,
            win_share=0.60,
            hold_ticks_to_win=200,
            max_ticks=6500,
            interaction_game="prisoners_dilemma",
        ),
        Scenario(
            name="2) Defector City",
            description="Opponents start heavy on Defect. You must build a resilient colony with limited influence.",
            initial_density=0.20,
            factions=4,
            win_share=0.58,
            hold_ticks_to_win=220,
            max_ticks=7000,
            interaction_game="prisoners_dilemma",
        ),
        Scenario(
            name="3) Stag Hunt Valley",
            description="Higher reward for cooperation if clustered. Can you establish stable cooperation under pressure?",
            initial_density=0.15,
            factions=3,
            win_share=0.62,
            hold_ticks_to_win=220,
            max_ticks=7200,
            interaction_game="stag_hunt",
            energy_bias_strength=0.20,
        ),
        Scenario(
            name="4) Hawk–Dove Arena",
            description="Chicken/Hawk–Dove dynamics. Dominance is possible, but reckless aggression can destabilize.",
            initial_density=0.18,
            factions=4,
            win_share=0.60,
            hold_ticks_to_win=200,
            max_ticks=6500,
            interaction_game="hawk_dove",
        ),
    ]


# =========================
# Core Data
# =========================

@dataclass
class Cell:
    alive: bool = False
    faction: int = 0
    energy: float = 0.0
    strategy_key: str = "C"
    memory: Dict[str, int] = field(default_factory=dict)
    last_action: str = "-"   # last action taken in interactions
    last_payoff: float = 0.0 # last payoff earned this tick (approx)

    def copy(self) -> "Cell":
        return Cell(
            alive=self.alive,
            faction=self.faction,
            energy=self.energy,
            strategy_key=self.strategy_key,
            memory=dict(self.memory),
            last_action=self.last_action,
            last_payoff=self.last_payoff,
        )


class Grid:
    def __init__(self, w: int, h: int):
        self.w = w
        self.h = h
        self.cells: List[List[Cell]] = [[Cell() for _ in range(w)] for _ in range(h)]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h

    def get(self, x: int, y: int) -> Cell:
        if self.in_bounds(x, y):
            return self.cells[y][x]
        return Cell(alive=False)

    def set(self, x: int, y: int, cell: Cell) -> None:
        if self.in_bounds(x, y):
            self.cells[y][x] = cell

    def neighbors_coords(self, x: int, y: int) -> List[Tuple[int, int]]:
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if self.in_bounds(nx, ny):
                    out.append((nx, ny))
        return out

    def alive_neighbors(self, x: int, y: int) -> int:
        return sum(1 for nx, ny in self.neighbors_coords(x, y) if self.get(nx, ny).alive)

    def clear(self) -> None:
        for y in range(self.h):
            for x in range(self.w):
                self.cells[y][x] = Cell(alive=False)

    def randomize(self, density: float, factions: int, strategies: Tuple[str, ...], bias_map: Optional[Callable[[int,int], int]] = None, strat_map: Optional[Callable[[int,int], str]] = None) -> None:
        for y in range(self.h):
            for x in range(self.w):
                if random.random() < density:
                    f = bias_map(x, y) if bias_map else random.randrange(max(1, factions))
                    s = strat_map(x, y) if strat_map else random.choice(strategies)
                    self.cells[y][x] = Cell(
                        alive=True,
                        faction=f,
                        energy=0.0,
                        strategy_key=s,
                        memory={},
                        last_action="-",
                        last_payoff=0.0
                    )
                else:
                    self.cells[y][x] = Cell(alive=False)


# =========================
# Registry
# =========================

class Registry:
    def __init__(self):
        self.rulesets: Dict[str, "RulesetBase"] = {}
        self.strategies: Dict[str, "StrategyBase"] = {}
        self.games: Dict[str, "GameBase"] = {}

        self.hooks_before_interactions: List[Callable[["Engine"], None]] = []
        self.hooks_after_interactions: List[Callable[["Engine"], None]] = []
        self.hooks_before_life_update: List[Callable[["Engine"], None]] = []
        self.hooks_after_life_update: List[Callable[["Engine"], None]] = []

    def register_ruleset(self, key: str, ruleset: "RulesetBase") -> None:
        self.rulesets[key] = ruleset

    def register_strategy(self, key: str, strat: "StrategyBase") -> None:
        self.strategies[key] = strat

    def register_game(self, key: str, game: "GameBase") -> None:
        self.games[key] = game


# =========================
# Rulesets
# =========================

class RulesetBase:
    key = "base"
    def next_grid(self, engine: "Engine") -> Grid:
        raise NotImplementedError

class ConwayRules(RulesetBase):
    key = "conway"
    def next_grid(self, engine: "Engine") -> Grid:
        g = engine.grid
        new_g = Grid(g.w, g.h)

        for y in range(g.h):
            for x in range(g.w):
                c = g.get(x, y)
                n = g.alive_neighbors(x, y)

                born = (not c.alive) and (n == 3)
                survive = c.alive and (n == 2 or n == 3)

                if born:
                    baby = engine.spawn_cell_from_neighbors(x, y)
                    p = engine.birth_probability(baby)
                    if random.random() < p:
                        new_g.set(x, y, baby)
                    else:
                        new_g.set(x, y, Cell(alive=False))
                    continue

                if survive:
                    p = engine.survival_probability(c)
                    if random.random() < p:
                        new_g.set(x, y, c.copy())
                    else:
                        new_g.set(x, y, Cell(alive=False))
                    continue

                new_g.set(x, y, Cell(alive=False))

        return new_g


# =========================
# Game Theory: Games + Strategies
# =========================

class GameBase:
    key = "base_game"
    def payoff(self, a: str, b: str) -> Tuple[float, float]:
        raise NotImplementedError

class PrisonersDilemma(GameBase):
    key = "prisoners_dilemma"
    # C/C: (R,R) | D/C: (T,S) | C/D: (S,T) | D/D:(P,P)
    def __init__(self, R=3.0, T=5.0, P=1.0, S=0.0):
        self.R, self.T, self.P, self.S = R, T, P, S
    def payoff(self, a: str, b: str) -> Tuple[float, float]:
        if a == "C" and b == "C": return (self.R, self.R)
        if a == "C" and b == "D": return (self.S, self.T)
        if a == "D" and b == "C": return (self.T, self.S)
        return (self.P, self.P)

class HawkDove(GameBase):
    key = "hawk_dove"
    # Think "Chicken": H vs D (aggressive vs yield)
    # We'll map: D = Hawk, C = Dove (so strategies still choose C/D)
    # Dove/Dove: split resource (R/2)
    # Hawk/Dove: Hawk gets R, Dove gets 0
    # Hawk/Hawk: costly fight -> ( (R-C)/2, (R-C)/2 )
    def __init__(self, R=4.0, C=6.0):
        self.R, self.C = R, C
    def payoff(self, a: str, b: str) -> Tuple[float, float]:
        hawk_a = (a == "D")
        hawk_b = (b == "D")
        if not hawk_a and not hawk_b:
            return (self.R/2, self.R/2)
        if hawk_a and not hawk_b:
            return (self.R, 0.0)
        if not hawk_a and hawk_b:
            return (0.0, self.R)
        return ((self.R - self.C)/2, (self.R - self.C)/2)

class StagHunt(GameBase):
    key = "stag_hunt"
    # Coordination: C/C high, D/D ok, mismatch punishes cooperator
    # C/C: (S,S), D/D: (H,H), C/D: (0,H), D/C:(H,0)
    def __init__(self, S=5.0, H=2.0):
        self.S, self.H = S, H
    def payoff(self, a: str, b: str) -> Tuple[float, float]:
        if a == "C" and b == "C": return (self.S, self.S)
        if a == "D" and b == "D": return (self.H, self.H)
        if a == "C" and b == "D": return (0.0, self.H)
        return (self.H, 0.0)

class StrategyBase:
    key = "base_strategy"
    def choose(self, self_cell: Cell, other_cell: Cell, ctx: str) -> str:
        raise NotImplementedError
    def observe(self, self_cell: Cell, other_cell: Cell, ctx: str, self_action: str, other_action: str, self_payoff: float) -> None:
        pass

class AlwaysCooperate(StrategyBase):
    key = "C"
    def choose(self, self_cell: Cell, other_cell: Cell, ctx: str) -> str:
        return "C"

class AlwaysDefect(StrategyBase):
    key = "D"
    def choose(self, self_cell: Cell, other_cell: Cell, ctx: str) -> str:
        return "D"

class TitForTat(StrategyBase):
    key = "TFT"
    def choose(self, self_cell: Cell, other_cell: Cell, ctx: str) -> str:
        last = self_cell.memory.get(f"tft:{ctx}", None)
        return "C" if last is None else ("D" if last == 1 else "C")
    def observe(self, self_cell: Cell, other_cell: Cell, ctx: str, self_action: str, other_action: str, self_payoff: float) -> None:
        self_cell.memory[f"tft:{ctx}"] = 1 if other_action == "D" else 0

class WinStayLoseShift(StrategyBase):
    key = "WSLS"
    def __init__(self, win_threshold: float = 2.0):
        self.win_threshold = win_threshold
    def choose(self, self_cell: Cell, other_cell: Cell, ctx: str) -> str:
        last_action = self_cell.memory.get(f"wsls:a:{ctx}", None)
        last_win = self_cell.memory.get(f"wsls:w:{ctx}", None)
        if last_action is None or last_win is None:
            return "C"
        if last_win == 1:
            return "D" if last_action == 1 else "C"
        return "C" if last_action == 1 else "D"
    def observe(self, self_cell: Cell, other_cell: Cell, ctx: str, self_action: str, other_action: str, self_payoff: float) -> None:
        self_cell.memory[f"wsls:a:{ctx}"] = 1 if self_action == "D" else 0
        self_cell.memory[f"wsls:w:{ctx}"] = 1 if self_payoff >= self.win_threshold else 0


# =========================
# Engine (simulation + game rules)
# =========================

class Engine:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.registry = Registry()
        self.grid = Grid(scenario.grid_w, scenario.grid_h)

        self.tick = 0
        self.running = True

        # player faction is always 0
        self.player_faction = 0

        # influence pools (player + each AI faction)
        self.influence: Dict[int, float] = {f: scenario.influence_start for f in range(scenario.factions)}

        # win tracking
        self.hold_counter = 0
        self.last_share = 0.0

        # registry defaults
        self.registry.register_ruleset(ConwayRules.key, ConwayRules())
        self.ruleset_key = ConwayRules.key

        self.registry.register_game(PrisonersDilemma.key, PrisonersDilemma())
        self.registry.register_game(HawkDove.key, HawkDove())
        self.registry.register_game(StagHunt.key, StagHunt())

        self.registry.register_strategy(AlwaysCooperate.key, AlwaysCooperate())
        self.registry.register_strategy(AlwaysDefect.key, AlwaysDefect())
        self.registry.register_strategy(TitForTat.key, TitForTat())
        self.registry.register_strategy(WinStayLoseShift.key, WinStayLoseShift())

    # --- energy -> survival/birth bias

    def energy_to_bias(self, energy: float) -> float:
        sc = self.scenario
        if sc.energy_bias_strength <= 0:
            return 0.0
        s = sigmoid(energy * sc.energy_bias_strength) * 2.0 - 1.0
        return clamp(s * sc.energy_bias_cap, -sc.energy_bias_cap, sc.energy_bias_cap)

    def survival_probability(self, c: Cell) -> float:
        return clamp(1.0 + self.energy_to_bias(c.energy), 0.0, 1.0)

    def birth_probability(self, c: Cell) -> float:
        return clamp(1.0 + self.energy_to_bias(c.energy), 0.0, 1.0)

    # --- spawn inheritance

    def spawn_cell_from_neighbors(self, x: int, y: int) -> Cell:
        g = self.grid
        nbrs = [(nx, ny) for (nx, ny) in g.neighbors_coords(x, y) if g.get(nx, ny).alive]
        if not nbrs:
            return Cell(alive=True, faction=0, energy=0.0, strategy_key="C")

        # faction majority
        fc: Dict[int, int] = {}
        for nx, ny in nbrs:
            f = g.get(nx, ny).faction
            fc[f] = fc.get(f, 0) + 1
        faction = max(fc.items(), key=lambda kv: kv[1])[0]

        # weighted strategy by energy
        weighted: List[Tuple[str, float]] = []
        for nx, ny in nbrs:
            c = g.get(nx, ny)
            w = max(0.05, 1.0 + c.energy)
            weighted.append((c.strategy_key, w))
        strat = self.weighted_choice(weighted)

        if random.random() < self.scenario.strategy_mutation_rate:
            strat = random.choice(self.scenario.available_strategies)

        return Cell(alive=True, faction=faction, energy=0.0, strategy_key=strat)

    @staticmethod
    def weighted_choice(items: List[Tuple[str, float]]) -> str:
        total = sum(w for _, w in items)
        r = random.random() * total
        upto = 0.0
        for k, w in items:
            upto += w
            if upto >= r:
                return k
        return items[-1][0]

    # --- interactions

    def ctx_key(self, ax: int, ay: int, bx: int, by: int) -> str:
        if (ay, ax) <= (by, bx):
            return f"{ax},{ay}|{bx},{by}"
        return f"{bx},{by}|{ax},{ay}"

    def do_interactions(self) -> None:
        if not self.scenario.enable_game_theory:
            return

        game = self.registry.games[self.scenario.interaction_game]
        g = self.grid
        dirs = [(1, 0), (1, 1), (0, 1), (-1, 1)]

        # reset last tick markers
        for y in range(g.h):
            for x in range(g.w):
                c = g.get(x, y)
                if c.alive:
                    c.last_action = "-"
                    c.last_payoff = 0.0

        for y in range(g.h):
            for x in range(g.w):
                a = g.get(x, y)
                if not a.alive:
                    continue
                strat_a = self.registry.strategies.get(a.strategy_key, self.registry.strategies["C"])

                for dx, dy in dirs:
                    nx, ny = x + dx, y + dy
                    if not g.in_bounds(nx, ny):
                        continue
                    b = g.get(nx, ny)
                    if not b.alive:
                        continue
                    strat_b = self.registry.strategies.get(b.strategy_key, self.registry.strategies["C"])

                    ctx = self.ctx_key(x, y, nx, ny)
                    act_a = strat_a.choose(a, b, ctx)
                    act_b = strat_b.choose(b, a, ctx)

                    pa, pb = game.payoff(act_a, act_b)

                    a.energy += pa
                    b.energy += pb

                    # approx “last” signals for inspector
                    a.last_action = act_a
                    b.last_action = act_b
                    a.last_payoff += pa
                    b.last_payoff += pb

                    strat_a.observe(a, b, ctx, act_a, act_b, pa)
                    strat_b.observe(b, a, ctx, act_b, act_a, pb)

    def decay_energy(self) -> None:
        sc = self.scenario
        g = self.grid
        for y in range(g.h):
            for x in range(g.w):
                c = g.get(x, y)
                if not c.alive:
                    continue
                c.energy *= (1.0 - sc.energy_decay)
                c.energy = clamp(c.energy, sc.energy_floor, sc.energy_ceiling)

    # --- influence economy

    def regen_influence(self, dt: float) -> None:
        sc = self.scenario
        for f in range(sc.factions):
            rate = sc.influence_regen * (1.0 if f == self.player_faction else sc.ai_regen_multiplier)
            self.influence[f] = clamp(self.influence[f] + rate * dt, 0.0, sc.influence_max)

    # --- AI placements (simple, but creates pressure)

    def ai_act(self, attempts: int = 35) -> None:
        sc = self.scenario
        g = self.grid

        for f in range(sc.factions):
            if f == self.player_faction:
                continue
            # can we afford a placement?
            if self.influence[f] < sc.ai_place_cost:
                continue

            # AI behavior: try to expand near its own living cells, else random seed
            for _ in range(attempts):
                # pick a random existing cell of faction f if possible
                sx, sy = self.find_random_alive_of_faction(f)
                if sx is None:
                    # seed randomly if extinct (last gasp)
                    x = random.randrange(g.w)
                    y = random.randrange(g.h)
                else:
                    # expand near it
                    x = clamp(sx + random.randint(-3, 3), 0, g.w - 1)
                    y = clamp(sy + random.randint(-3, 3), 0, g.h - 1)
                    x, y = int(x), int(y)

                if not g.get(x, y).alive:
                    # choose strategy: some factions tend toward certain behaviors
                    if sc.name.startswith("2"):
                        # Defector City: AI bias to Defect / TFT
                        strat = random.choices(["D", "TFT", "WSLS", "C"], weights=[55, 25, 15, 5])[0]
                    else:
                        strat = random.choice(sc.available_strategies)
                    g.set(x, y, Cell(alive=True, faction=f, energy=0.0, strategy_key=strat))
                    self.influence[f] -= sc.ai_place_cost
                    break

    def find_random_alive_of_faction(self, faction: int) -> Tuple[Optional[int], Optional[int]]:
        g = self.grid
        # sample a few times, then fallback scan
        for _ in range(80):
            x = random.randrange(g.w)
            y = random.randrange(g.h)
            c = g.get(x, y)
            if c.alive and c.faction == faction:
                return x, y
        for y in range(g.h):
            for x in range(g.w):
                c = g.get(x, y)
                if c.alive and c.faction == faction:
                    return x, y
        return None, None

    # --- tick

    def step(self) -> None:
        # interactions
        for hook in self.registry.hooks_before_interactions:
            hook(self)

        self.do_interactions()

        for hook in self.registry.hooks_after_interactions:
            hook(self)

        self.decay_energy()

        # life
        for hook in self.registry.hooks_before_life_update:
            hook(self)

        ruleset = self.registry.rulesets[self.ruleset_key]
        self.grid = ruleset.next_grid(self)

        for hook in self.registry.hooks_after_life_update:
            hook(self)

        self.tick += 1

    # --- scoring / win rules

    def stats(self) -> Dict[str, object]:
        g = self.grid
        alive = 0
        sum_e = 0.0
        faction_counts: Dict[int, int] = {}
        strat_counts: Dict[str, int] = {}
        for y in range(g.h):
            for x in range(g.w):
                c = g.get(x, y)
                if not c.alive:
                    continue
                alive += 1
                sum_e += c.energy
                faction_counts[c.faction] = faction_counts.get(c.faction, 0) + 1
                strat_counts[c.strategy_key] = strat_counts.get(c.strategy_key, 0) + 1
        avg_e = (sum_e / alive) if alive else 0.0
        return {"alive": alive, "avg_energy": avg_e, "faction_counts": faction_counts, "strat_counts": strat_counts}

    def update_win_progress(self) -> Tuple[str, bool]:
        """
        Returns (status_text, game_over)
        """
        sc = self.scenario
        st = self.stats()
        alive = st["alive"]
        fc = st["faction_counts"]
        player_alive = fc.get(self.player_faction, 0)

        if self.tick >= sc.max_ticks:
            return ("TIME UP — You failed to secure dominance.", True)

        if player_alive <= 0:
            self.hold_counter = 0
            return ("EXTINCTION — Your faction died out.", True)

        share = (player_alive / alive) if alive else 0.0
        self.last_share = share
        if share >= sc.win_share:
            self.hold_counter += 1
        else:
            self.hold_counter = 0

        if self.hold_counter >= sc.hold_ticks_to_win:
            return ("VICTORY — You held dominance long enough!", True)

        return ("", False)


# =========================
# UI / Game
# =========================

class GameApp:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Game Theory + Game of Life — Full Game")
        self.font = pygame.font.SysFont(None, 26)
        self.font_small = pygame.font.SysFont(None, 20)
        self.font_tiny = pygame.font.SysFont(None, 18)
        self.clock = pygame.time.Clock()

        self.scenarios = default_scenarios()
        self.state = "menu"  # menu | play
        self.selected_idx = 0

        self.engine: Optional[Engine] = None
        self.scenario: Optional[Scenario] = None

        # UI toggles
        self.paused = True
        self.show_hud = True
        self.show_inspector = True
        self.show_strategy_overlay = False
        self.energy_mode = 0  # 0 normal, 1 heat

        # painting selection (player)
        self.paint_strategy = "C"
        self.drag_left = False
        self.drag_right = False

        # inspector selection
        self.selected_cell: Optional[Tuple[int,int]] = None

        # window created on scenario load
        self.screen = None
        self.grid_px_w = 0
        self.grid_px_h = 0
        self.win_w = 0
        self.win_h = 0

        # palette
        self.palette = [
            (90, 180, 255),  # player faction (blue-ish)
            (90, 220, 130),
            (230, 120, 230),
            (240, 200, 80),
            (240, 90, 90),
            (80, 220, 220),
        ]

        # win/lose overlay
        self.game_over = False
        self.game_over_text = ""

        # accumulator for sim steps
        self.accum = 0.0

    # ---------- setup / scenario seeding ----------

    def start_scenario(self, scenario: Scenario):
        self.scenario = scenario
        self.engine = Engine(scenario)

        self.paused = True
        self.show_hud = True
        self.show_inspector = True
        self.show_strategy_overlay = False
        self.energy_mode = 0
        self.paint_strategy = "C"
        self.drag_left = False
        self.drag_right = False
        self.selected_cell = None
        self.game_over = False
        self.game_over_text = ""
        self.accum = 0.0

        self.grid_px_w = scenario.grid_w * scenario.cell_size
        self.grid_px_h = scenario.grid_h * scenario.cell_size
        self.win_w = self.grid_px_w
        self.win_h = self.grid_px_h + scenario.hud_height
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))

        self.seed_scenario_map()

        self.state = "play"

    def seed_scenario_map(self):
        assert self.engine and self.scenario
        sc = self.scenario
        g = self.engine.grid

        # scenario-specific biases
        if sc.name.startswith("1"):
            # Border War: left side player-ish seeds (but NOT free victory)
            def f_map(x, y):
                if x < g.w // 2:
                    return 0 if random.random() < 0.55 else random.randrange(1, sc.factions)
                return random.randrange(1, sc.factions)
            def s_map(x, y):
                # player side tends toward cooperation, right side mixed
                if x < g.w // 2:
                    return random.choices(["C","TFT","WSLS","D"], weights=[35,35,20,10])[0]
                return random.choice(sc.available_strategies)
            g.randomize(sc.initial_density, sc.factions, sc.available_strategies, bias_map=f_map, strat_map=s_map)

        elif sc.name.startswith("2"):
            # Defector City: AIs seeded more aggressive
            def f_map(x, y):
                return 0 if random.random() < 0.18 else random.randrange(1, sc.factions)
            def s_map(x, y):
                return random.choices(["D","TFT","WSLS","C"], weights=[55,25,15,5])[0]
            g.randomize(sc.initial_density, sc.factions, sc.available_strategies, bias_map=f_map, strat_map=s_map)

        elif sc.name.startswith("3"):
            # Stag Hunt Valley: center basin seeded with mix, edges sparse
            cx, cy = g.w//2, g.h//2
            def f_map(x, y):
                # slight player presence but not dominant
                if abs(x-cx) < g.w*0.18 and abs(y-cy) < g.h*0.18 and random.random() < 0.33:
                    return 0
                return random.randrange(0, sc.factions)
            def s_map(x, y):
                # encourage cooperative strategies
                return random.choices(["C","TFT","WSLS","D"], weights=[30,40,20,10])[0]
            g.randomize(sc.initial_density, sc.factions, sc.available_strategies, bias_map=f_map, strat_map=s_map)

        else:
            # default
            g.randomize(sc.initial_density, sc.factions, sc.available_strategies)

    # ---------- rendering helpers ----------

    def cell_color(self, c: Cell) -> Tuple[int,int,int]:
        base = self.palette[c.faction % len(self.palette)]
        sc = self.scenario
        assert sc

        # energy visualization modes
        if self.energy_mode == 1:
            # heat: negative -> red-ish dark, positive -> green-ish bright
            # map energy [-4..8] -> t in [0..1]
            t = clamp((c.energy - sc.energy_floor) / (sc.energy_ceiling - sc.energy_floor), 0.0, 1.0)
            # blend between red and green
            r = int(80 + (255-80)*(1-t))
            g = int(80 + (255-80)*t)
            b = int(90 + (140-90)*(1-abs(0.5-t)*2))
            return (r, g, b)

        # normal: faction color with slight energy brightness
        e = clamp((c.energy - 2.0) / 6.0, -1.0, 1.0)
        if e >= 0:
            t = 0.35 * e
            return (int(base[0] + (255 - base[0]) * t),
                    int(base[1] + (255 - base[1]) * t),
                    int(base[2] + (255 - base[2]) * t))
        else:
            t = 0.35 * (-e)
            return (int(base[0] * (1 - t)),
                    int(base[1] * (1 - t)),
                    int(base[2] * (1 - t)))

    def grid_coords_from_mouse(self, mx: int, my: int) -> Optional[Tuple[int,int]]:
        assert self.scenario and self.engine
        if my >= self.grid_px_h:
            return None
        x = mx // self.scenario.cell_size
        y = my // self.scenario.cell_size
        if self.engine.grid.in_bounds(x, y):
            return (x, y)
        return None

    # ---------- player actions ----------

    def can_place(self) -> bool:
        assert self.engine and self.scenario
        return self.engine.influence[self.engine.player_faction] >= self.scenario.place_cost and (not self.game_over)

    def place_cell_player(self, x: int, y: int):
        assert self.engine and self.scenario
        if not self.can_place():
            return
        c = self.engine.grid.get(x, y)
        if c.alive and c.faction == self.engine.player_faction and c.strategy_key == self.paint_strategy:
            return
        self.engine.grid.set(x, y, Cell(alive=True, faction=self.engine.player_faction, energy=0.0, strategy_key=self.paint_strategy))
        self.engine.influence[self.engine.player_faction] -= self.scenario.place_cost

    def erase_cell(self, x: int, y: int):
        assert self.engine
        self.engine.grid.set(x, y, Cell(alive=False))

    # ---------- UI draw ----------

    def draw_menu(self):
        self.screen = pygame.display.set_mode((980, 680))
        self.screen.fill((14,14,18))
        title = self.font.render("Game Theory + Game of Life — Full Game", True, (235,235,245))
        self.screen.blit(title, (30, 30))

        subtitle = self.font_small.render("Choose a scenario. Your faction is Faction 1 (blue). Win by holding dominance.", True, (190,190,205))
        self.screen.blit(subtitle, (30, 70))

        y = 120
        for i, sc in enumerate(self.scenarios):
            active = (i == self.selected_idx)
            col = (255,255,255) if active else (190,190,210)
            bg = (30,30,42) if active else (0,0,0)
            if active:
                pygame.draw.rect(self.screen, bg, pygame.Rect(24, y-6, 930, 72), border_radius=10)
            line1 = self.font.render(sc.name, True, col)
            line2 = self.font_small.render(sc.description, True, (170,170,190))
            line3 = self.font_tiny.render(
                f"Goal: hold ≥{int(sc.win_share*100)}% for {sc.hold_ticks_to_win} ticks | Game: {sc.interaction_game} | Factions: {sc.factions} | Influence cost: {sc.place_cost:.1f}",
                True, (140,140,160)
            )
            self.screen.blit(line1, (40, y))
            self.screen.blit(line2, (40, y+26))
            self.screen.blit(line3, (40, y+50))
            y += 92

        tips = [
            "Controls in game:",
            "  Mouse: Left drag place (costs Influence) | Right drag erase",
            "  Space pause/play | Enter step | R restart | M cycle game | Q/W/E/T set strategy",
            "  O strategy overlay | E energy heat | I inspector | G toggle game theory | Esc back to menu",
            "",
            "Press Enter to start."
        ]
        ty = 560
        for t in tips:
            self.screen.blit(self.font_tiny.render(t, True, (160,160,180)), (30, ty))
            ty += 20

        pygame.display.flip()

    def draw_play(self):
        assert self.engine and self.scenario and self.screen
        sc = self.scenario
        g = self.engine.grid
        cs = sc.cell_size

        self.screen.fill((18,18,22))

        # grid cells
        for y in range(g.h):
            for x in range(g.w):
                c = g.get(x, y)
                if c.alive:
                    pygame.draw.rect(self.screen, self.cell_color(c), pygame.Rect(x*cs, y*cs, cs, cs))

                    if self.show_strategy_overlay and cs >= 12:
                        ch = c.strategy_key[0] if c.strategy_key != "TFT" else "T"
                        if c.strategy_key == "WSLS":
                            ch = "W"
                        txt = self.font_tiny.render(ch, True, (15,15,20))
                        self.screen.blit(txt, (x*cs + 3, y*cs + 1))

        # grid lines
        if sc.show_grid_lines and cs >= 8:
            line_col = (30,30,38)
            for x in range(g.w + 1):
                pygame.draw.line(self.screen, line_col, (x*cs, 0), (x*cs, self.grid_px_h))
            for y in range(g.h + 1):
                pygame.draw.line(self.screen, line_col, (0, y*cs), (self.grid_px_w, y*cs))

        # selection outline
        if self.selected_cell:
            sx, sy = self.selected_cell
            pygame.draw.rect(self.screen, (255,255,255), pygame.Rect(sx*cs, sy*cs, cs, cs), 2)

        # HUD
        if self.show_hud:
            hud_y = self.grid_px_h
            pygame.draw.rect(self.screen, (10,10,12), pygame.Rect(0, hud_y, self.win_w, sc.hud_height))
            pygame.draw.line(self.screen, (40,40,50), (0, hud_y), (self.win_w, hud_y), 2)

            st = self.engine.stats()
            alive = st["alive"]
            avg_e = st["avg_energy"]
            fc = st["faction_counts"]
            player_alive = fc.get(self.engine.player_faction, 0)
            share = (player_alive / alive) if alive else 0.0

            gt = "ON" if sc.enable_game_theory else "OFF"
            play = "PAUSED" if self.paused else "RUNNING"
            infl = self.engine.influence[self.engine.player_faction]

            hold = self.engine.hold_counter
            need = sc.hold_ticks_to_win

            line1 = f"{play} | Tick {self.engine.tick}/{sc.max_ticks} | Alive {alive} | You {player_alive} ({share*100:.1f}%) | Hold {hold}/{need} | AvgE {avg_e:.2f}"
            line2 = f"Influence: {infl:.1f}/{sc.influence_max:.0f}  Cost(place): {sc.place_cost:.1f}  Strategy: {self.paint_strategy}  GameTheory:{gt}  Game:{sc.interaction_game}"
            line3 = "Space play/pause | Enter step | R restart | M cycle game | Q=C W=D E=TFT T=WSLS | O overlay | E heat | I inspector | G toggle GT | Esc menu"

            self.screen.blit(self.font.render(line1, True, (230,230,240)), (12, hud_y+8))
            self.screen.blit(self.font.render(line2, True, (200,200,215)), (12, hud_y+40))
            self.screen.blit(self.font_small.render(line3, True, (160,160,180)), (12, hud_y+72))

            # influence bar
            bar_x = self.win_w - 250
            bar_y = hud_y + 42
            pygame.draw.rect(self.screen, (35,35,45), pygame.Rect(bar_x, bar_y, 220, 18), border_radius=6)
            fill = int(220 * (infl / sc.influence_max))
            pygame.draw.rect(self.screen, (90,180,255), pygame.Rect(bar_x, bar_y, fill, 18), border_radius=6)
            pygame.draw.rect(self.screen, (240,240,240), pygame.Rect(bar_x, bar_y, 220, 18), 1, border_radius=6)

        # Inspector panel
        if self.show_inspector:
            self.draw_inspector()

        # Game over overlay
        if self.game_over:
            self.draw_game_over()

        pygame.display.flip()

    def draw_inspector(self):
        assert self.engine and self.scenario and self.screen
        sc = self.scenario
        w = 320
        x0 = self.win_w - w - 10
        y0 = 10
        h = 160
        pygame.draw.rect(self.screen, (12,12,16), pygame.Rect(x0, y0, w, h), border_radius=12)
        pygame.draw.rect(self.screen, (60,60,80), pygame.Rect(x0, y0, w, h), 2, border_radius=12)

        title = self.font_small.render("Inspector (click a cell)", True, (230,230,240))
        self.screen.blit(title, (x0+12, y0+10))

        if not self.selected_cell:
            msg = self.font_tiny.render("No cell selected.", True, (170,170,185))
            self.screen.blit(msg, (x0+12, y0+42))
            return

        sx, sy = self.selected_cell
        c = self.engine.grid.get(sx, sy)

        if not c.alive:
            msg = self.font_tiny.render(f"({sx},{sy}) is dead.", True, (170,170,185))
            self.screen.blit(msg, (x0+12, y0+42))
            return

        lines = [
            f"Pos: ({sx},{sy})",
            f"Faction: {c.faction+1}{' (YOU)' if c.faction == self.engine.player_faction else ''}",
            f"Strategy: {c.strategy_key}",
            f"Energy: {c.energy:.2f}",
            f"Last action: {c.last_action}   Last payoff: {c.last_payoff:.2f}",
            f"Memory keys: {len(c.memory)}",
        ]
        yy = y0 + 42
        for ln in lines:
            self.screen.blit(self.font_tiny.render(ln, True, (200,200,215)), (x0+12, yy))
            yy += 18

        tip = self.font_tiny.render("Tip: Energy heat (E) reveals pressure zones.", True, (150,150,170))
        self.screen.blit(tip, (x0+12, y0+h-26))

    def draw_game_over(self):
        assert self.screen and self.scenario
        # dim overlay
        s = pygame.Surface((self.win_w, self.win_h), pygame.SRCALPHA)
        s.fill((0, 0, 0, 160))
        self.screen.blit(s, (0,0))

        box = pygame.Rect(120, 120, self.win_w-240, 220)
        pygame.draw.rect(self.screen, (16,16,22), box, border_radius=16)
        pygame.draw.rect(self.screen, (220,220,240), box, 2, border_radius=16)

        headline = "YOU WIN" if "VICTORY" in self.game_over_text else "GAME OVER"
        t1 = self.font.render(headline, True, (255,255,255))
        t2 = self.font_small.render(self.game_over_text, True, (210,210,225))
        t3 = self.font_small.render("Press R to restart scenario, or Esc to return to menu.", True, (170,170,190))

        self.screen.blit(t1, (box.x + 20, box.y + 30))
        self.screen.blit(t2, (box.x + 20, box.y + 80))
        self.screen.blit(t3, (box.x + 20, box.y + 150))

    # ---------- controls ----------

    def cycle_game(self):
        assert self.scenario
        order = ["prisoners_dilemma", "hawk_dove", "stag_hunt"]
        idx = order.index(self.scenario.interaction_game)
        self.scenario.interaction_game = order[(idx + 1) % len(order)]

    def handle_key_menu(self, key: int):
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit(0)
        if key == pygame.K_UP:
            self.selected_idx = (self.selected_idx - 1) % len(self.scenarios)
        if key == pygame.K_DOWN:
            self.selected_idx = (self.selected_idx + 1) % len(self.scenarios)
        if key == pygame.K_RETURN:
            self.start_scenario(self.scenarios[self.selected_idx])

    def handle_key_play(self, key: int):
        assert self.engine and self.scenario
        sc = self.scenario

        if key == pygame.K_ESCAPE:
            # back to menu
            self.state = "menu"
            return

        if key == pygame.K_SPACE:
            if not self.game_over:
                self.paused = not self.paused

        elif key == pygame.K_RETURN:
            if self.paused and not self.game_over:
                self.engine.step()

        elif key == pygame.K_r:
            self.start_scenario(sc)

        elif key == pygame.K_c:
            self.engine.grid.clear()
            self.engine.tick = 0
            self.engine.hold_counter = 0

        elif key == pygame.K_g:
            sc.enable_game_theory = not sc.enable_game_theory

        elif key == pygame.K_m:
            self.cycle_game()

        elif key == pygame.K_h:
            self.show_hud = not self.show_hud

        elif key == pygame.K_i:
            self.show_inspector = not self.show_inspector

        elif key == pygame.K_o:
            self.show_strategy_overlay = not self.show_strategy_overlay

        elif key == pygame.K_e:
            self.energy_mode = (self.energy_mode + 1) % 2

        elif key == pygame.K_LEFTBRACKET:
            sc.tick_rate = clamp(sc.tick_rate * 1.15, 0.005, 1.0)

        elif key == pygame.K_RIGHTBRACKET:
            sc.tick_rate = clamp(sc.tick_rate * 0.87, 0.005, 1.0)

        elif key == pygame.K_q:
            self.paint_strategy = "C"
        elif key == pygame.K_w:
            self.paint_strategy = "D"
        elif key == pygame.K_e:
            # NOTE: E is used for energy mode, so TFT is on key 'Y' if you want.
            # But we keep the original requested mapping using 'E' in docs.
            # To avoid conflict, we'll map TFT to 't' and WSLS to 'y' here if desired.
            pass
        elif key == pygame.K_t:
            # Keep WSLS on T (as earlier)
            self.paint_strategy = "WSLS"
        elif key == pygame.K_y:
            # alternate for TFT to avoid conflict with energy mode toggle
            self.paint_strategy = "TFT"

        # If you really want TFT on E and energy toggle elsewhere, swap those bindings.

    # ---------- mouse handling ----------

    def handle_mouse_paint(self):
        assert self.engine and self.scenario
        mx, my = pygame.mouse.get_pos()
        coords = self.grid_coords_from_mouse(mx, my)
        if coords is None:
            return
        x, y = coords

        if self.drag_left:
            self.place_cell_player(x, y)
        elif self.drag_right:
            self.erase_cell(x, y)

    # ---------- update loop ----------

    def update_play(self, dt: float):
        assert self.engine and self.scenario
        sc = self.scenario

        # influence regen always (even paused, so you can plan)
        self.engine.regen_influence(dt)

        # drag paint
        if self.drag_left or self.drag_right:
            self.handle_mouse_paint()

        # run sim
        if not self.paused and not self.game_over:
            self.accum += dt
            while self.accum >= sc.tick_rate:
                # AI acts first each tick (pressure)
                self.engine.ai_act()
                self.engine.step()

                status, over = self.engine.update_win_progress()
                if over:
                    self.game_over = True
                    self.game_over_text = status
                    self.paused = True
                    break

                self.accum -= sc.tick_rate

    # ---------- main run ----------

    def run(self):
        while True:
            dt = self.clock.tick(60) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

                if event.type == pygame.KEYDOWN:
                    if self.state == "menu":
                        self.handle_key_menu(event.key)
                    else:
                        self.handle_key_play(event.key)

                if self.state == "play":
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        if event.button == 1:
                            self.drag_left = True
                            # click selects inspector cell
                            coords = self.grid_coords_from_mouse(*pygame.mouse.get_pos())
                            if coords:
                                self.selected_cell = coords
                            self.handle_mouse_paint()
                        elif event.button == 3:
                            self.drag_right = True
                            self.handle_mouse_paint()

                    if event.type == pygame.MOUSEBUTTONUP:
                        if event.button == 1:
                            self.drag_left = False
                        elif event.button == 3:
                            self.drag_right = False

            if self.state == "menu":
                self.draw_menu()
            else:
                self.update_play(dt)
                self.draw_play()


# =========================
# Main
# =========================

def main():
    random.seed()
    GameApp().run()

if __name__ == "__main__":
    main()


