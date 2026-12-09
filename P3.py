"""Gurobi implementation of Bolat's static aircraft-gate assignment model P3."""

from collections.abc import Sequence
from math import isfinite

from gurobipy import GRB, Model, Var, quicksum


def build_p3_model(
    arrivals: Sequence[float],
    departures: Sequence[float],
    number_of_gates: int,
    horizon: float,
) -> tuple[Model, dict[tuple[int, int], Var]]:
    """Build P3 for identical gates and arrival-sorted flights.

    Flight indices in the model are 1-based; index 0 is the start of the
    horizon and index N + 1 is its end. Overlapping flight pairs are fixed to
    zero, rather than assigned the paper's large infeasibility penalty.
    """
    if len(arrivals) != len(departures):
        raise ValueError("arrivals and departures must have the same length")
    if isinstance(number_of_gates, bool) or not isinstance(number_of_gates, int):
        raise TypeError("number_of_gates must be an integer")
    if number_of_gates < 1:
        raise ValueError("number_of_gates must be positive")
    if not isfinite(horizon) or horizon < 0:
        raise ValueError("horizon must be a finite, non-negative number")

    number_of_flights = len(arrivals)
    if number_of_flights < number_of_gates:
        raise ValueError("P3 requires at least one flight per gate")

    for flight, (arrival, departure) in enumerate(
        zip(arrivals, departures, strict=True), start=1
    ):
        if not isfinite(arrival) or not isfinite(departure):
            raise ValueError(f"flight {flight} times must be finite numbers")
        if arrival < 0 or departure < arrival or departure > horizon:
            raise ValueError(
                f"flight {flight} must satisfy 0 <= arrival <= departure <= horizon"
            )
        if flight > 1 and arrival < arrivals[flight - 2]:
            raise ValueError("flights must be sorted by non-decreasing arrival time")

    end = number_of_flights + 1
    model = Model("AircraftGateAssignment_P3")
    idle_periods: dict[tuple[int, int], float] = {}
    y: dict[tuple[int, int], Var] = {}

    for i in range(number_of_flights + 1):
        for j in range(i + 1, end + 1):
            if i == 0 and j == end:
                idle_time = horizon
            elif i == 0:
                idle_time = arrivals[j - 1]
            elif j == end:
                idle_time = horizon - departures[i - 1]
            else:
                idle_time = max(0.0, arrivals[j - 1] - departures[i - 1])

            feasible = (
                i == 0
                or j == end
                or arrivals[j - 1] >= departures[i - 1]
            )
            idle_periods[i, j] = idle_time
            y[i, j] = model.addVar(
                vtype=GRB.BINARY,
                ub=1 if feasible else 0,
                name=f"Y[{i},{j}]",
            )

    model.addConstr(
        quicksum(y.values()) == number_of_flights + number_of_gates,
        name="total_idle_periods",
    )
    model.addConstr(
        quicksum(y[0, j] for j in range(1, number_of_flights + 1))
        >= number_of_gates,
        name="first_flights",
    )
    model.addConstr(
        quicksum(y[i, end] for i in range(1, number_of_flights + 1))
        >= number_of_gates,
        name="last_flights",
    )
    for j in range(1, number_of_flights + 1):
        model.addConstr(
            quicksum(y[i, j] for i in range(j)) == 1,
            name=f"one_predecessor[{j}]",
        )
    for i in range(1, number_of_flights + 1):
        model.addConstr(
            quicksum(y[i, j] for j in range(i + 1, end + 1)) == 1,
            name=f"one_successor[{i}]",
        )

    model.setObjective(
        quicksum(idle_periods[i, j] ** 2 * variable for (i, j), variable in y.items()),
        GRB.MINIMIZE,
    )
    return model, y


def solve_paper_example() -> None:
    """Solve the 10-flight, 3-gate example in the paper's Appendix 1."""
    flights = [
        (2, 7),
        (2, 5),
        (2, 8),
        (7, 13),
        (9, 16),
        (10, 22),
        (15, 21),
        (18, 28),
        (23, 28),
        (24, 28),
    ]
    arrivals = [arrival for arrival, _ in flights]
    departures = [departure for _, departure in flights]
    horizon = 30

    model, y = build_p3_model(arrivals, departures, number_of_gates=3, horizon=horizon)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"P3 did not find an optimal solution (status {model.Status})")

    if abs(model.ObjVal - 52) > 1e-6:
        raise AssertionError(f"paper example objective was 52, got {model.ObjVal:g}")

    number_of_flights = len(flights)
    end = number_of_flights + 1
    successor = {
        i: j
        for (i, j), variable in y.items()
        if variable.X > 0.5 and i != 0 and j != end
    }
    starts = sorted(
        j for (i, j), variable in y.items() if i == 0 and j != end and variable.X > 0.5
    )

    print(f"Optimal sum of squared idle times: {model.ObjVal:.0f}")
    for gate, first_flight in enumerate(starts, start=1):
        sequence = [first_flight]
        while sequence[-1] in successor:
            sequence.append(successor[sequence[-1]])
        flight_numbers = [str(flight) for flight in sequence]
        print(f"Gate {gate}: flights {', '.join(flight_numbers)}")


if __name__ == "__main__":
    solve_paper_example()