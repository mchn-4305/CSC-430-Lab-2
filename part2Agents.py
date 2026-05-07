from model import (
    Location,
    IceStone,
    FireStone,
    WizardMoves,
    GameAction,
    GameState,
    WizardSpells,
    NeutralStone,
    Wall,
)
from agents import WizardAgent

import z3
from z3 import Solver, Bool, Int, Or, Not, And, Implies, If

def _solve_masyu(state: GameState, allow_spells: bool):
    grid_size = state.grid_size
    start = state.active_entity_location

    directions = {
        "U": WizardMoves.UP,
        "D": WizardMoves.DOWN,
        "L": WizardMoves.LEFT,
        "R": WizardMoves.RIGHT,
    }

    def neighbor(loc: Location, direction: str) -> Location:
        dr, dc = directions[direction].value
        return Location(loc.row + dr, loc.col + dc)

    def in_bounds(loc: Location) -> bool:
        return 0 <= loc.row < grid_size[0] and 0 <= loc.col < grid_size[1]

    def loc_name(loc: Location) -> str:
        return f"r{loc.row}_c{loc.col}"

    def move_between(a: Location, b: Location) -> WizardMoves:
        dr = b.row - a.row
        dc = b.col - a.col

        for move in (WizardMoves.UP, WizardMoves.DOWN, WizardMoves.LEFT, WizardMoves.RIGHT):
            if move.value == (dr, dc):
                return move

        return WizardMoves.STAY

    cells = []
    for r in range(grid_size[0]):
        for c in range(grid_size[1]):
            loc = Location(r, c)
            if not isinstance(state.tile_grid[r][c], Wall):
                cells.append(loc)

    cell_set = set(cells)
    n_cells = len(cells)

    stone_locs = []
    fire_locs = []
    ice_locs = []
    neutral_locs = []

    for loc in cells:
        tile = state.tile_grid[loc.row][loc.col]

        if isinstance(tile, FireStone):
            stone_locs.append(loc)
            fire_locs.append(loc)
        elif isinstance(tile, IceStone):
            stone_locs.append(loc)
            ice_locs.append(loc)
        elif isinstance(tile, NeutralStone):
            stone_locs.append(loc)
            neutral_locs.append(loc)

    if not allow_spells and neutral_locs:
        return None

    selected = {loc: Bool(f"selected_{loc_name(loc)}") for loc in cells}
    rank = {loc: Int(f"rank_{loc_name(loc)}") for loc in cells}

    edges = {}

    for loc in cells:
        for direction in ("D", "R"):
            other = neighbor(loc, direction)

            if in_bounds(other) and other in cell_set:
                key = tuple(sorted((loc, other)))
                edges[key] = Bool(f"edge_{loc_name(key[0])}_{loc_name(key[1])}")

    def edge_between(a: Location, b: Location):
        if not in_bounds(a) or not in_bounds(b):
            return z3.BoolVal(False)

        if a not in cell_set or b not in cell_set:
            return z3.BoolVal(False)

        if abs(a.row - b.row) + abs(a.col - b.col) != 1:
            return z3.BoolVal(False)

        key = tuple(sorted((a, b)))
        return edges.get(key, z3.BoolVal(False))

    def dir_edge(loc: Location, direction: str):
        return edge_between(loc, neighbor(loc, direction))

    def edge_count(loc: Location):
        return sum(If(dir_edge(loc, direction), 1, 0) for direction in directions)

    def vertical_straight(loc: Location):
        return And(dir_edge(loc, "U"), dir_edge(loc, "D"))

    def horizontal_straight(loc: Location):
        return And(dir_edge(loc, "L"), dir_edge(loc, "R"))

    def straight(loc: Location):
        return Or(vertical_straight(loc), horizontal_straight(loc))

    def turn(loc: Location):
        return Or(
            And(dir_edge(loc, "U"), dir_edge(loc, "L")),
            And(dir_edge(loc, "U"), dir_edge(loc, "R")),
            And(dir_edge(loc, "D"), dir_edge(loc, "L")),
            And(dir_edge(loc, "D"), dir_edge(loc, "R")),
        )

    def continued_edge_away_from(center: Location, direction_from_center: str):
        first = neighbor(center, direction_from_center)
        second = neighbor(first, direction_from_center)
        return edge_between(first, second)

    def add_common_constraints(solver):
        solver.add(selected[start])
        solver.add(rank[start] == 0)

        for loc in cells:
            deg = edge_count(loc)

            solver.add(Implies(selected[loc], deg == 2))
            solver.add(Implies(Not(selected[loc]), deg == 0))

            solver.add(rank[loc] >= 0)
            solver.add(rank[loc] <= n_cells)
            solver.add(Implies(Not(selected[loc]), rank[loc] == 0))

        for loc in stone_locs:
            solver.add(selected[loc])

        for loc in cells:
            if loc == start:
                continue

            lower_neighbors = []

            for direction in directions:
                other = neighbor(loc, direction)

                if other in cell_set:
                    lower_neighbors.append(
                        And(
                            edge_between(loc, other),
                            selected[other],
                            rank[other] < rank[loc],
                        )
                    )

            solver.add(
                Implies(
                    selected[loc],
                    And(rank[loc] > 0, Or(*lower_neighbors)),
                )
            )

    if allow_spells:
        solver = z3.Optimize()
        fire_type = {loc: Bool(f"fire_type_{loc_name(loc)}") for loc in stone_locs}

        add_common_constraints(solver)

        for loc in stone_locs:
            solver.add(Implies(fire_type[loc], turn(loc)))

            for direction in directions:
                solver.add(
                    Implies(
                        fire_type[loc],
                        Implies(
                            dir_edge(loc, direction),
                            continued_edge_away_from(loc, direction),
                        ),
                    )
                )

            solver.add(Implies(Not(fire_type[loc]), straight(loc)))

            solver.add(
                Implies(
                    Not(fire_type[loc]),
                    Implies(
                        vertical_straight(loc),
                        Or(
                            Not(continued_edge_away_from(loc, "U")),
                            Not(continued_edge_away_from(loc, "D")),
                        ),
                    ),
                )
            )

            solver.add(
                Implies(
                    Not(fire_type[loc]),
                    Implies(
                        horizontal_straight(loc),
                        Or(
                            Not(continued_edge_away_from(loc, "L")),
                            Not(continued_edge_away_from(loc, "R")),
                        ),
                    ),
                )
            )

        costs = []

        for loc in stone_locs:
            tile = state.tile_grid[loc.row][loc.col]

            if isinstance(tile, FireStone):
                costs.append(If(fire_type[loc], 0, 10))
            elif isinstance(tile, IceStone):
                costs.append(If(fire_type[loc], 15, 0))
            else:
                costs.append(If(fire_type[loc], 15, 10))

        total_cost = sum(costs) if costs else 0
        solver.minimize(total_cost)

    else:
        solver = Solver()
        fire_type = {}

        add_common_constraints(solver)

        for loc in fire_locs:
            fire_type[loc] = True

            solver.add(turn(loc))

            for direction in directions:
                solver.add(
                    Implies(
                        dir_edge(loc, direction),
                        continued_edge_away_from(loc, direction),
                    )
                )

        for loc in ice_locs:
            fire_type[loc] = False

            solver.add(straight(loc))

            solver.add(
                Implies(
                    vertical_straight(loc),
                    Or(
                        Not(continued_edge_away_from(loc, "U")),
                        Not(continued_edge_away_from(loc, "D")),
                    ),
                )
            )

            solver.add(
                Implies(
                    horizontal_straight(loc),
                    Or(
                        Not(continued_edge_away_from(loc, "L")),
                        Not(continued_edge_away_from(loc, "R")),
                    ),
                )
            )

    if solver.check() != z3.sat:
        return None

    model = solver.model()

    adjacency = {loc: [] for loc in cells}

    for key, edge_var in edges.items():
        if z3.is_true(model.eval(edge_var, model_completion=True)):
            a, b = key
            adjacency[a].append(b)
            adjacency[b].append(a)

    if start not in adjacency or len(adjacency[start]) != 2:
        return None

    path = [start]
    previous = None
    current = start
    next_loc = sorted(adjacency[start])[0]

    for _ in range(n_cells + 1):
        previous = current
        current = next_loc
        path.append(current)

        if current == start:
            break

        options = [loc for loc in adjacency[current] if loc != previous]

        if not options:
            return None

        next_loc = options[0]

    if path[-1] != start:
        return None

    desired_fire = {}

    if allow_spells:
        for loc in stone_locs:
            desired_fire[loc] = z3.is_true(
                model.eval(fire_type[loc], model_completion=True)
            )
    else:
        for loc in fire_locs:
            desired_fire[loc] = True

        for loc in ice_locs:
            desired_fire[loc] = False

    actions = []
    visited_for_spell = set()

    for i in range(len(path) - 1):
        loc = path[i]

        if allow_spells and loc in desired_fire and loc not in visited_for_spell:
            tile = state.tile_grid[loc.row][loc.col]
            should_be_fire = desired_fire[loc]

            if should_be_fire and not isinstance(tile, FireStone):
                actions.append(WizardSpells.FIREBALL)
            elif not should_be_fire and not isinstance(tile, IceStone):
                actions.append(WizardSpells.FREEZE)

            visited_for_spell.add(loc)

        actions.append(move_between(path[i], path[i + 1]))

    return actions


class PuzzleWizard(WizardAgent):

    def react(self, state: GameState) -> WizardMoves:
        if not hasattr(self, "solution") or not self.solution:
            solution = _solve_masyu(state, False)

            if solution is None:
                return WizardMoves.STAY

            self.solution = solution

        return self.solution.pop(0)


class SpellCastingPuzzleWizard(WizardAgent):

    def react(self, state: GameState) -> GameAction:
        if not hasattr(self, "solution") or not self.solution:
            solution = _solve_masyu(state, True)

            if solution is None:
                return WizardMoves.STAY

            self.solution = solution

        return self.solution.pop(0)