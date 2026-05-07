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
        # Return the grid cell next to loc in the given direction
        dr, dc = directions[direction].value
        return Location(loc.row + dr, loc.col + dc)

    def in_bounds(loc: Location) -> bool:
        # Check whether a location is inside the board
        return 0 <= loc.row < grid_size[0] and 0 <= loc.col < grid_size[1]

    def loc_name(loc: Location) -> str:
        # Build a unique name for a location
        return f"r{loc.row}_c{loc.col}"

    def move_between(a: Location, b: Location) -> WizardMoves:
        # Convert two adjacent path locations into the matching wizard move
        dr = b.row - a.row
        dc = b.col - a.col

        for move in (WizardMoves.UP, WizardMoves.DOWN, WizardMoves.LEFT, WizardMoves.RIGHT):
            if move.value == (dr, dc):
                return move
            
        return WizardMoves.STAY

    # Build the list of all passable cells
    cells = []
    for r in range(grid_size[0]):
        for c in range(grid_size[1]):
            loc = Location(r, c)
            if not isinstance(state.tile_grid[r][c], Wall):
                cells.append(loc)

    # Store passable cells in a set for fast membership checks
    cell_set = set(cells)

    # Count passable cells
    # upper bound for connectivity ranks.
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

    # a normal PuzzleWizard cannot solve a map with Neutral Stones
    if not allow_spells and neutral_locs:
        return None

    # selected[loc] is True if this cell is part of the final loop
    selected = {loc: Bool(f"selected_{loc_name(loc)}") for loc in cells}

    # rank[loc] is an integer used to prove all selected cells are connected
    # back to the wizard's starting location
    rank = {loc: Int(f"rank_{loc_name(loc)}") for loc in cells}

    # edges[(a, b)] is True if the final loop uses the edge between adjacent cells a and b
    edges = {}

    # Build one undirected edge variable for each adjacent pair of passable cells
    for loc in cells:
        for direction in ("D", "R"):
            other = neighbor(loc, direction)

            if in_bounds(other) and other in cell_set:
                key = tuple(sorted((loc, other)))
                edges[key] = Bool(f"edge_{loc_name(key[0])}_{loc_name(key[1])}")

    def edge_between(a: Location, b: Location):
        # Return the Z3 edge variable between a and b
        # If the edge is impossible, return False
        if not in_bounds(a) or not in_bounds(b):
            return z3.BoolVal(False)

        if a not in cell_set or b not in cell_set:
            return z3.BoolVal(False)

        if abs(a.row - b.row) + abs(a.col - b.col) != 1:
            return z3.BoolVal(False)

        key = tuple(sorted((a, b)))
        return edges.get(key, z3.BoolVal(False))

    def dir_edge(loc: Location, direction: str):
        # Return the edge from loc in the given direction
        return edge_between(loc, neighbor(loc, direction))

    def edge_count(loc: Location):
        # Count how many selected edges touch this cell
        # returns the cell's degree in the final path
        return sum(If(dir_edge(loc, direction), 1, 0) for direction in directions)

    def vertical_straight(loc: Location):
        # The path goes straight vertically through loc
        return And(dir_edge(loc, "U"), dir_edge(loc, "D"))

    def horizontal_straight(loc: Location):
        # The path goes straight horizontally through loc
        return And(dir_edge(loc, "L"), dir_edge(loc, "R"))

    def straight(loc: Location):
        # The path goes straight through loc, either vertically or horizontally
        return Or(vertical_straight(loc), horizontal_straight(loc))

    def turn(loc: Location):
        # The path turns at loc
        # A turn uses one vertical edge and one horizontal edge
        return Or(
            And(dir_edge(loc, "U"), dir_edge(loc, "L")),
            And(dir_edge(loc, "U"), dir_edge(loc, "R")),
            And(dir_edge(loc, "D"), dir_edge(loc, "L")),
            And(dir_edge(loc, "D"), dir_edge(loc, "R")),
        )

    def continued_edge_away_from(center: Location, direction_from_center: str):
        # Check whether the path continues straight after leaving center in the given direction
        first = neighbor(center, direction_from_center)
        second = neighbor(first, direction_from_center)
        return edge_between(first, second)

    def add_common_constraints(solver):
        # The wizard's starting cell must be part of the loop.
        solver.add(selected[start])

        # The starting cell is the root of the connectivity ranking.
        solver.add(rank[start] == 0)

        for loc in cells:
            deg = edge_count(loc)

            # If a cell is selected, exactly two path edges touch it
            # This gives the cell one way in and one way out
            solver.add(Implies(selected[loc], deg == 2))

            # If a cell is not selected, no path edges may touch it
            # prevents path edges from passing through unselected cells
            solver.add(Implies(Not(selected[loc]), deg == 0))

            # Ranks must stay within a safe finite range.
            solver.add(rank[loc] >= 0)
            solver.add(rank[loc] <= n_cells)

            # Unselected cells do not matter for connectivity so force their rank to 0
            solver.add(Implies(Not(selected[loc]), rank[loc] == 0))

        # Every stone must be included in the loop
        for loc in stone_locs:
            solver.add(selected[loc])

        for loc in cells:
            if loc == start:
                continue

            lower_neighbors = []

            # Build a list of selected edge-neighbors with smaller ranks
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

            # Connectivity constraint
            # Every selected non-start cell must have a selected path-neighbor with a smaller rank.
            # prevents disconnected loops because every selected cell
            # must be able to trace backward through smaller ranks to the start
            solver.add(
                Implies(
                    selected[loc],
                    And(rank[loc] > 0, Or(*lower_neighbors)),
                )
            )

    if allow_spells:
        # Use Optimize instead of Solver because we must minimize mana.
        solver = z3.Optimize()

        # fire_type[loc] is True if this stone should be treated as Fire
        # fire_type[loc] is False if this stone should be treated as Ice
        fire_type = {loc: Bool(f"fire_type_{loc_name(loc)}") for loc in stone_locs}

        # Add loop, degree, stone-selection, and connectivity constraints
        add_common_constraints(solver)

        for loc in stone_locs:
            # fire_type => turn
            solver.add(Implies(fire_type[loc], turn(loc)))

            for direction in directions:
                # fire_type AND edge in a direction => continue straight away.
                # If this stone is Fire and the path leaves it in a direction,
                # then the neighboring cell in that direction must continue
                # straight away from the Fire Stone
                solver.add(
                    Implies(
                        fire_type[loc],
                        Implies(
                            dir_edge(loc, direction),
                            continued_edge_away_from(loc, direction),
                        ),
                    )
                )

            # not fire_type => straight
            solver.add(Implies(Not(fire_type[loc]), straight(loc)))

            # Ice vertical rule:
            # If this stone is Ice and the path goes vertically through it,
            # then at least one vertical neighbor must NOT continue straight
            # creates a turn immediately before or after the Ice Stone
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

            # Ice horizontal rule:
            # If this stone is Ice and the path goes horizontally through it,
            # then at least one horizontal neighbor must NOT continue straight
            # creates a turn immediately before or after the Ice Stone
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

        # Build the mana-cost expression for every stone
        costs = []

        for loc in stone_locs:
            tile = state.tile_grid[loc.row][loc.col]

            if isinstance(tile, FireStone):
                # Existing Fire kept as Fire costs 0
                # Existing Fire changed to Ice costs 10 because FREEZE costs 10
                costs.append(If(fire_type[loc], 0, 10))

            elif isinstance(tile, IceStone):
                # Existing Ice changed to Fire costs 15 because FIREBALL costs 15
                # Existing Ice kept as Ice costs 0
                costs.append(If(fire_type[loc], 15, 0))

            else:
                # Neutral changed to Fire costs 15
                # Neutral changed to Ice costs 10
                costs.append(If(fire_type[loc], 15, 10))

        # Minimize total mana spent across all spell choices
        total_cost = sum(costs) if costs else 0
        solver.minimize(total_cost)

    else:
        # Use a regular solver because we only need any valid solution
        solver = Solver()

        # In normal mode, stone types are fixed
        fire_type = {}

        # Add loop, degree, stone-selection, and connectivity constraints
        add_common_constraints(solver)

        for loc in fire_locs:
            fire_type[loc] = True

            # Fire Stone => turn
            # Every original Fire Stone must be a turn
            solver.add(turn(loc))

            for direction in directions:
                # Fire Stone outgoing edge => continue straight away
                # If the path leaves a Fire Stone in a direction,
                # the next cell must continue straight in that same direction
                solver.add(
                    Implies(
                        dir_edge(loc, direction),
                        continued_edge_away_from(loc, direction),
                    )
                )

        for loc in ice_locs:
            fire_type[loc] = False

            # Ice Stone => straight.
            # Every original Ice Stone must be passed through in a straight line.
            solver.add(straight(loc))

            # Ice vertical rule
            # If the Ice Stone is used vertically,
            # then at least one vertical neighbor must turn.
            solver.add(
                Implies(
                    vertical_straight(loc),
                    Or(
                        Not(continued_edge_away_from(loc, "U")),
                        Not(continued_edge_away_from(loc, "D")),
                    ),
                )
            )

            # Ice horizontal rule
            # If the Ice Stone is used horizontally,
            # then at least one horizontal neighbor must turn
            solver.add(
                Implies(
                    horizontal_straight(loc),
                    Or(
                        Not(continued_edge_away_from(loc, "L")),
                        Not(continued_edge_away_from(loc, "R")),
                    ),
                )
            )

    # Ask Z3 whether the constraints can be satisfied
    # If not, there is no valid puzzle solution under these rules
    if solver.check() != z3.sat:
        return None

    # Get Z3's satisfying assignment
    # This tells us which edges/cells/types Z3 chose
    model = solver.model()

    # Convert true edge variables from the Z3 model into a normal Python graph
    adjacency = {loc: [] for loc in cells}

    for key, edge_var in edges.items():
        # If Z3 chose this edge, connect its two endpoints in the adjacency map
        if z3.is_true(model.eval(edge_var, model_completion=True)):
            a, b = key
            adjacency[a].append(b)
            adjacency[b].append(a)

    # The start must have exactly two path neighbors in a valid loop
    if start not in adjacency or len(adjacency[start]) != 2:
        return None

    # Follow the solved loop starting from the wizard's location
    path = [start]
    previous = None
    current = start

    # The start has two possible loop directions
    # Pick first one
    next_loc = sorted(adjacency[start])[0]

    # Walk through the adjacency graph until we return to the start
    for _ in range(n_cells + 1):
        previous = current
        current = next_loc
        path.append(current)

        # The loop is complete once it returns to the wizard's start
        if current == start:
            break

        # Each path cell has two neighbors
        # where we came from and where we go next
        options = [loc for loc in adjacency[current] if loc != previous]

        if not options:
            return None

        next_loc = options[0]

    # If the path did not close back at the start, reject it
    if path[-1] != start:
        return None

    # Build a Python dictionary describing the desired final stone type
    desired_fire = {}

    if allow_spells:
        # In spell mode, read the chosen Fire/Ice type from the Z3 model
        for loc in stone_locs:
            desired_fire[loc] = z3.is_true(
                model.eval(fire_type[loc], model_completion=True)
            )
    else:
        # In normal mode, original Fire and Ice types are fixed
        for loc in fire_locs:
            desired_fire[loc] = True

        for loc in ice_locs:
            desired_fire[loc] = False

    # Convert the solved path into actual game actions
    actions = []

    # Track which stones we have already handled for spell casting
    visited_for_spell = set()

    for i in range(len(path) - 1):
        loc = path[i]

        # If spell mode is enabled and this stone needs to change type,
        # cast the correct spell before moving away from the stone
        if allow_spells and loc in desired_fire and loc not in visited_for_spell:
            tile = state.tile_grid[loc.row][loc.col]
            should_be_fire = desired_fire[loc]

            # Cast FIREBALL if this stone needs to be Fire and it is not already Fire,
            if should_be_fire and not isinstance(tile, FireStone):
                actions.append(WizardSpells.FIREBALL)
                
            # Cast FREEZE if this stone needs to be Ice and it is not already Ice,
            elif not should_be_fire and not isinstance(tile, IceStone):
                actions.append(WizardSpells.FREEZE)

            visited_for_spell.add(loc)

        # Add the movement action from this path cell to the next path cell
        actions.append(move_between(path[i], path[i + 1]))

    return actions


class PuzzleWizard(WizardAgent):

    def react(self, state: GameState) -> WizardMoves:
        # Solve the normal Masyu puzzle once, then cache the action list
        if not hasattr(self, "solution") or not self.solution:
            solution = _solve_masyu(state, False)

            # If no solution exists, do nothing
            if solution is None:
                return WizardMoves.STAY

            self.solution = solution

        # Return the next move in the precomputed solution
        return self.solution.pop(0)


class SpellCastingPuzzleWizard(WizardAgent):

    def react(self, state: GameState) -> GameAction:
        # Solve the spell-casting Masyu puzzle once, then cache the action list
        if not hasattr(self, "solution") or not self.solution:
            solution = _solve_masyu(state, True)

            # If no solution exists, do nothing
            if solution is None:
                return WizardMoves.STAY

            self.solution = solution

        # Return the next move or spell in the precomputed solution
        return self.solution.pop(0)