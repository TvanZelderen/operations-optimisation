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
