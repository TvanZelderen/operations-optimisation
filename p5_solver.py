"""Gurobi solver for Bolat's heterogeneous-gate aircraft assignment model P5."""

from p3_model import BinaryLinearModel, BinaryVariable, LinearConstraint
from p3_solver import solve_with_gurobi
from problem import AircraftGateProblem
from solution import Solution


def build_p5_model(problem: AircraftGateProblem) -> BinaryLinearModel:
    """Create the gate-indexed P5 binary linear model."""
    number_of_flights = problem.number_of_flights
    number_of_gates = problem.number_of_gates
    end = number_of_flights + 1

    def idle_time_for_arc(i: int, j: int, gate: int) -> float | None:
        gate_index = gate - 1
        if i == 0 and j == end:
            return problem.gate_close[gate_index] - problem.gate_open[gate_index]
        if i == 0:
            return problem.arrivals[j - 1] - problem.gate_open[gate_index]
        if j == end:
            return problem.gate_close[gate_index] - problem.departures[i - 1]
        gap = problem.arrivals[j - 1] - problem.departures[i - 1]
        return gap if gap >= 0 else None

    def arc_is_feasible(i: int, j: int, gate: int) -> bool:
        gate_index = gate - 1
        if i == 0 and j == end:
            return True
        if i == 0:
            return (
                problem.compatible[j - 1][gate_index]
                and problem.arrivals[j - 1] >= problem.gate_open[gate_index]
                and problem.departures[j - 1] <= problem.gate_close[gate_index]
            )
        if j == end:
            return (
                problem.compatible[i - 1][gate_index]
                and problem.arrivals[i - 1] >= problem.gate_open[gate_index]
                and problem.departures[i - 1] <= problem.gate_close[gate_index]
            )
        return (
            problem.compatible[i - 1][gate_index]
            and problem.compatible[j - 1][gate_index]
            and problem.arrivals[i - 1] >= problem.gate_open[gate_index]
            and problem.departures[i - 1] <= problem.gate_close[gate_index]
            and problem.arrivals[j - 1] >= problem.gate_open[gate_index]
            and problem.departures[j - 1] <= problem.gate_close[gate_index]
            and problem.arrivals[j - 1] >= problem.departures[i - 1]
        )

    variables: list[BinaryVariable] = []
    for gate in range(1, number_of_gates + 1):
        for i in range(number_of_flights + 1):
            for j in range(i + 1, end + 1):
                idle_time = idle_time_for_arc(i, j, gate)
                feasible = idle_time is not None and arc_is_feasible(i, j, gate)
                key = (i, j, gate)
                variables.append(
                    BinaryVariable(
                        key=key,
                        name=f"Y[{i},{j},{gate}]",
                        objective_coefficient=(
                            idle_time**2 if feasible and idle_time is not None else 0.0
                        ),
                        upper_bound=1.0 if feasible else 0.0,
                    )
                )

    constraints: list[LinearConstraint] = [
        LinearConstraint(
            name="total_idle_periods",
            coefficients=tuple((variable.key, 1.0) for variable in variables),
            sense="==",
            rhs=number_of_flights + number_of_gates,
        )
    ]

    for gate in range(1, number_of_gates + 1):
        constraints.append(
            LinearConstraint(
                name=f"one_first_arc[{gate}]",
                coefficients=tuple(
                    ((0, j, gate), 1.0) for j in range(1, end + 1)
                ),
                sense="<=",
                rhs=1.0,
            )
        )

    for j in range(1, number_of_flights + 1):
        constraints.append(
            LinearConstraint(
                name=f"one_predecessor[{j}]",
                coefficients=tuple(
                    ((i, j, gate), 1.0)
                    for gate in range(1, number_of_gates + 1)
                    for i in range(j)
                ),
                sense="==",
                rhs=1.0,
            )
        )
    for i in range(1, number_of_flights + 1):
        constraints.append(
            LinearConstraint(
                name=f"one_successor[{i}]",
                coefficients=tuple(
                    ((i, j, gate), 1.0)
                    for gate in range(1, number_of_gates + 1)
                    for j in range(i + 1, end + 1)
                ),
                sense="==",
                rhs=1.0,
            )
        )

    for i in range(number_of_flights):
        for j in range(i + 1, number_of_flights + 1):
            for gate in range(1, number_of_gates + 1):
                coefficients = [((i, j, gate), 1.0)]
                coefficients.extend(
                    ((j, v, other_gate), 1.0)
                    for other_gate in range(1, number_of_gates + 1)
                    if other_gate != gate
                    for v in range(j + 1, end + 1)
                )
                constraints.append(
                    LinearConstraint(
                        name=f"continuity[{i},{j},{gate}]",
                        coefficients=tuple(coefficients),
                        sense="<=",
                        rhs=1.0,
                    )
                )

    return BinaryLinearModel(
        name="AircraftGateAssignment_P5",
        variables=tuple(variables),
        constraints=tuple(constraints),
    )


def solve_p5(problem: AircraftGateProblem) -> Solution:
    """Solve P5 and return a feasibility-checked gate assignment."""
    result = solve_with_gurobi(build_p5_model(problem))
    assignments: dict[int, list[int]] = {
        gate: [] for gate in range(1, problem.number_of_gates + 1)
    }
    active_arcs = {
        arc for arc, value in result.variable_values.items() if value > 0.5
    }

    for gate in assignments:
        starts = [
            j for (i, j, arc_gate) in active_arcs
            if i == 0 and arc_gate == gate and j != problem.number_of_flights + 1
        ]
        if not starts:
            continue
        flight = starts[0]
        while True:
            assignments[gate].append(flight)
            successors = [
                j for (i, j, arc_gate) in active_arcs
                if i == flight and arc_gate == gate
            ]
            if not successors or successors[0] == problem.number_of_flights + 1:
                break
            flight = successors[0]

    solution = Solution(
        {gate: tuple(flights) for gate, flights in assignments.items()}
    )
    violations = solution.violations(problem)
    if violations:
        raise RuntimeError(f"Extracted solution is infeasible: {violations}")
    recomputed = solution.objective(problem)
    if abs(recomputed - result.objective_value) > 1e-6:
        raise AssertionError(
            f"model objective {result.objective_value:g} != "
            f"recomputed objective {recomputed:g}"
        )
    return solution
