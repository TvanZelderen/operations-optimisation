import pytest

from p5_solver import solve_p5
from problem import AircraftGateProblem, paper_example


def test_p5_solves_paper_example():
    problem = paper_example()

    solution = solve_p5(problem)

    assert solution.is_feasible(problem)
    assert solution.objective(problem) == pytest.approx(52)


def test_p5_respects_gate_compatibility_and_allows_empty_gate():
    problem = AircraftGateProblem(
        arrivals=(2,),
        departures=(4,),
        gate_open=(0, 0),
        gate_close=(10, 10),
        compatible=((True, False),),
        horizon=10,
    )

    solution = solve_p5(problem)

    assert solution.assignments == {1: (1,), 2: ()}
    assert solution.is_feasible(problem)
    assert solution.objective(problem) == pytest.approx(140)


def test_p5_uses_gate_specific_open_and_close_times():
    problem = AircraftGateProblem(
        arrivals=(3, 7),
        departures=(5, 9),
        gate_open=(1, 2),
        gate_close=(10, 11),
        compatible=((True, False), (False, True)),
        horizon=12,
    )

    solution = solve_p5(problem)

    assert solution.assignments == {1: (1,), 2: (2,)}
    assert solution.is_feasible(problem)
    assert solution.objective(problem) == pytest.approx(58)
