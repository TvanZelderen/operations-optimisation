"""Every solver on every scenario.

Each scenario is a tiny instance with a known answer (the brute-force optimum).
Exact solvers (P3, P5) must hit it; the GA only has to be feasible.

Solvers that do not exist yet are skipped. P3's known limits are strict xfails:
P3 either refuses the instance (ValueError) or its own referee check rejects
what it found (RuntimeError). If P3 ever passes one, the run fails loudly.
"""

import importlib
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest

from brute_force import brute_force, brute_force_optimum
from p3_solver import solve_p3
from problem import LARGE, SMALL, AircraftGateProblem, paper_example


def _load(module: str, name: str) -> Callable | None:
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        return None


# Expected module/function names for the solvers still to come.
SOLVERS = {
    "p3": solve_p3,
    "p5": _load("p5_solver", "solve_p5"),
    "ga": _load("ga_solver", "solve_ga"),
}
EXACT = {"p3", "p5"}


@dataclass(frozen=True)
class Scenario:
    name: str
    build: Callable[[], AircraftGateProblem]
    optimum: float  # brute-force optimum, pinned in test_pinned_optimum_is_brute_force
    p3_limit: bool  # P3 cannot handle it


def gate_windows() -> AircraftGateProblem:
    """Gate 2 closes at 20; flight 2 departs at 25 and must use gate 1."""
    problem = AircraftGateProblem.homogeneous((0, 5, 12), (10, 25, 20), 2, horizon=30)
    return replace(problem, gate_close=(30, 20))


def size_matching() -> AircraftGateProblem:
    """Flight 1 is large and only fits gate 2; flights 2 and 3 are small."""
    flight_size, gate_size = (LARGE, SMALL, SMALL), (SMALL, LARGE)
    problem = AircraftGateProblem.homogeneous((0, 0, 6), (10, 5, 10), 2, horizon=12)
    return replace(
        problem,
        flight_size=flight_size,
        gate_size=gate_size,
        compatible=tuple(tuple(f <= g for g in gate_size) for f in flight_size),
    )


def sparse() -> AircraftGateProblem:
    """3 flights, 5 gates: some gates must stay empty."""
    return AircraftGateProblem.homogeneous((0, 6, 11), (5, 10, 15), 5, horizon=20)


def buffer() -> AircraftGateProblem:
    """Flight 1 (0-5) and flight 4 (5-10) touch; only gates 2 and 3 (buffer 0)
    can chain them. Flights 2 and 3 overlap everything.

    P3 numbers chains by first flight, so chain (1, 4) lands on gate 1.
    """
    problem = AircraftGateProblem.homogeneous((0, 0, 0, 5), (5, 10, 10, 10), 3, horizon=10)
    return replace(problem, buffer=(1, 0, 0))


def blocking() -> AircraftGateProblem:
    """Gates 1-2 on pier A (2 blocks 1), gate 3 on pier B.

    Flights 1 and 2 both depart at 5, so they may not sit at gates 1 and 2,
    which is exactly where P3 puts them.
    """
    problem = AircraftGateProblem.homogeneous((0, 0, 0), (5, 5, 8), 3, horizon=10)
    return replace(
        problem,
        buffer=(0, 1, 0),
        pushback_blocks=((), (1,), ()),
        gate_labels=("A1", "A2", "B1"),
    )


SCENARIOS = [
    Scenario("paper", paper_example, 52, p3_limit=False),
    Scenario("gate_windows", gate_windows, 54, p3_limit=True),
    Scenario("size_matching", size_matching, 9, p3_limit=True),
    Scenario("sparse", sparse, 1307, p3_limit=True),
    Scenario("buffer", buffer, 0, p3_limit=True),
    Scenario("blocking", blocking, 54, p3_limit=True),
]


def overfilled() -> AircraftGateProblem:
    """4 flights on the ground at once, 3 gates: no static plan exists."""
    return AircraftGateProblem.homogeneous((0, 1, 2, 3), (10,) * 4, 3, horizon=20)


def _cases():
    for scenario in SCENARIOS:
        for name in SOLVERS:
            marks = []
            if name == "p3" and scenario.p3_limit:
                marks.append(pytest.mark.xfail(
                    raises=(ValueError, RuntimeError), strict=True,
                    reason="known P3 limitation",
                ))
            yield pytest.param(scenario, name, marks=marks, id=f"{scenario.name}-{name}")


@pytest.mark.parametrize(("scenario", "solver"), list(_cases()))
def test_solver_handles_scenario(scenario: Scenario, solver: str):
    solve = SOLVERS[solver]
    if solve is None:
        pytest.skip(f"{solver} not implemented yet")
    problem = scenario.build()
    solution = solve(problem)
    assert solution.violations(problem) == []
    if solver in EXACT:
        assert solution.objective(problem) == pytest.approx(scenario.optimum)


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_overfilled_problem_is_reported_infeasible(solver: str):
    solve = SOLVERS[solver]
    if solve is None:
        pytest.skip(f"{solver} not implemented yet")
    with pytest.raises(ValueError, match="infeasible"):
        solve(overfilled())


# --- The oracle itself ----------------------------------------------------------

@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_pinned_optimum_is_brute_force(scenario: Scenario):
    assert brute_force_optimum(scenario.build()) == pytest.approx(scenario.optimum)


def test_overfilled_has_no_feasible_assignment():
    assert brute_force(overfilled()) is None


def test_scenarios_that_p3_fails_are_still_feasible():
    for scenario in SCENARIOS:
        assert brute_force(scenario.build()) is not None, scenario.name
