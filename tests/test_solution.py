from dataclasses import replace

from problem import AircraftGateProblem
from solution import Solution


def test_overlapping_flights_at_same_gate_are_reported() -> None:
    problem = AircraftGateProblem.homogeneous(
        arrivals=(0, 4),
        departures=(5, 8),
        number_of_gates=1,
        horizon=10,
    )
    solution = Solution(assignments={1: (1, 2)})

    assert "gate 1: flight 2 overlaps flight 1" in solution.violations(problem)


def test_flights_at_same_gate_can_touch_without_overlapping() -> None:
    problem = AircraftGateProblem.homogeneous(
        arrivals=(0, 5),
        departures=(5, 8),
        number_of_gates=1,
        horizon=10,
    )
    solution = Solution(assignments={1: (1, 2)})

    assert solution.violations(problem) == []


# --- Gate buffer --------------------------------------------------------------

def one_gate_with_buffer(arrivals, departures, buffer=1) -> AircraftGateProblem:
    problem = AircraftGateProblem.homogeneous(arrivals, departures, 1, horizon=10)
    return replace(problem, buffer=(buffer,))


def test_flight_inside_buffer_is_reported() -> None:
    problem = one_gate_with_buffer((0, 5), (5, 8))
    violations = Solution({1: (1, 2)}).violations(problem)

    assert "gate 1: flight 2 arrives within buffer after flight 1" in violations
    assert not any("overlaps" in v for v in violations)


def test_gap_equal_to_buffer_is_feasible() -> None:
    problem = one_gate_with_buffer((0, 6), (5, 8))
    solution = Solution({1: (1, 2)})

    assert solution.violations(problem) == []
    assert solution.objective(problem) == 0**2 + 1**2 + 2**2  # buffer counts as idle


def test_zero_buffer_allows_back_to_back() -> None:
    problem = one_gate_with_buffer((0, 5), (5, 8), buffer=0)
    assert Solution({1: (1, 2)}).violations(problem) == []


# --- Pushback blocking --------------------------------------------------------
# Gates 1-3 on one pier, position = gate number. Gate 3 blocks 2 and 1,
# gate 2 blocks 1; gate 1 is at the terminal end and blocks nothing.

def pier(departures, buffer=(1, 1, 1)) -> AircraftGateProblem:
    problem = AircraftGateProblem.homogeneous(
        [0] * len(departures), departures, number_of_gates=3, horizon=20
    )
    return replace(problem, buffer=buffer, pushback_blocks=((), (1,), (2, 1)))


def test_same_block_pushback_further_in_is_reported() -> None:
    problem = pier((5, 5))
    violations = Solution({1: (1,), 2: (2,), 3: ()}).violations(problem)

    assert violations == ["flight 1 at gate 1 pushes back while flight 2 at gate 2 pushes back"]


def test_blocking_reaches_two_gates() -> None:
    problem = pier((5, 5))
    assert not Solution({1: (1,), 2: (), 3: (2,)}).is_feasible(problem)


def test_pushback_further_out_is_not_blocked() -> None:
    # "If A3 pushes, A4 can push": gate 1 pushes during [5, 7); gate 2, further
    # out, starts its pushback at 6 inside that window and is not blocked.
    problem = pier((5, 6), buffer=(2, 1, 1))
    assert Solution({1: (1,), 2: (2,), 3: ()}).is_feasible(problem)


def test_pushback_after_the_window_is_fine() -> None:
    problem = pier((6, 5))
    assert Solution({1: (1,), 2: (2,), 3: ()}).is_feasible(problem)


def test_gate_without_buffer_blocks_nothing() -> None:
    problem = pier((5, 5), buffer=(0, 0, 0))
    assert Solution({1: (1,), 2: (2,), 3: ()}).is_feasible(problem)
