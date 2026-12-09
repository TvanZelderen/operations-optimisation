"""Gurobi adapter and runnable entry point for the P3 paper example."""

from dataclasses import dataclass
from typing import Hashable

import matplotlib.pyplot as plt
from gurobipy import GRB, Model, quicksum

from p3_model import BinaryLinearModel, build_p3_model
from p3_problem import paper_example


@dataclass(frozen=True)
class BinarySolution:
    objective_value: float
    variable_values: dict[Hashable, float]


def solve_with_gurobi(linear_model: BinaryLinearModel) -> BinarySolution:
    """Translate a solver-independent binary linear model to Gurobi."""
    model = Model(linear_model.name)
    variables = {
        variable.key: model.addVar(
            lb=0,
            ub=variable.upper_bound,
            vtype=GRB.BINARY,
            name=variable.name,
        )
        for variable in linear_model.variables
    }

    for constraint in linear_model.constraints:
        expression = quicksum(
            coefficient * variables[key]
            for key, coefficient in constraint.coefficients
        )
        if constraint.sense == "==":
            model.addConstr(expression == constraint.rhs, name=constraint.name)
        elif constraint.sense == "<=":
            model.addConstr(expression <= constraint.rhs, name=constraint.name)
        else:
            model.addConstr(expression >= constraint.rhs, name=constraint.name)

    objective = quicksum(
        variable.objective_coefficient * variables[variable.key]
        for variable in linear_model.variables
    )
    objective_sense = (
        GRB.MINIMIZE
        if linear_model.objective_sense == "minimize"
        else GRB.MAXIMIZE
    )
    model.setObjective(objective, objective_sense)
    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi did not find an optimal solution (status {model.Status})")

    return BinarySolution(
        objective_value=model.ObjVal,
        variable_values={key: variable.X for key, variable in variables.items()},
    )


def visualize_assignment(
    problem: AircraftGateProblem,
    assignments: dict[int, list[int]],
    objective_value: float,
) -> None:
    """Plot assigned flights as time intervals on one lane per gate."""
    fig, ax = plt.subplots(figsize=(12, max(4, 0.7 * problem.number_of_gates)))
    colors = plt.get_cmap("tab10")

    for gate in range(1, problem.number_of_gates + 1):
        y = gate - 1
        color = colors((gate - 1) % 10)
        ax.hlines(y, 0, problem.horizon, color="0.85", linewidth=1, zorder=0)

        for flight in assignments[gate]:
            arrival = problem.arrivals[flight - 1]
            departure = problem.departures[flight - 1]
            label = f"Gate {gate}" if flight == assignments[gate][0] else None
            if departure == arrival:
                ax.plot(
                    arrival,
                    y,
                    marker="|",
                    markersize=18,
                    color=color,
                    label=label,
                )
            else:
                ax.barh(
                    y,
                    departure - arrival,
                    left=arrival,
                    height=0.6,
                    color=color,
                    edgecolor="black",
                    label=label,
                )
            ax.text(
                (arrival + departure) / 2,
                y,
                f"F{flight}",
                ha="center",
                va="center",
                fontsize=9,
                zorder=2,
            )

    ax.set_xlim(0, problem.horizon)
    ax.set_ylim(-0.5, problem.number_of_gates - 0.5)
    ax.invert_yaxis()
    ax.set_yticks(
        range(problem.number_of_gates),
        [f"Gate {gate}" for gate in range(1, problem.number_of_gates + 1)],
    )
    ax.set_xlabel("Time units")
    ax.set_ylabel("Gate")
    ax.set_title(f"P3 aircraft-gate assignment (objective {objective_value:.0f})")
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="best", framealpha=0.5)
    fig.tight_layout()
    plt.show()


def solve_paper_example() -> None:
    problem = paper_example()
    print(problem.format_idle_time_matrix())

    formulation = build_p3_model(problem)
    solution = solve_with_gurobi(formulation)
    if abs(solution.objective_value - 52) > 1e-6:
        raise AssertionError(
            f"paper example objective was 52, got {solution.objective_value:g}"
        )

    end = problem.number_of_flights + 1
    active_arcs = {
        arc
        for arc, value in solution.variable_values.items()
        if value > 0.5
    }
    successors = {
        i: j for i, j in active_arcs if i != 0 and j != end
    }
    starts = sorted(j for i, j in active_arcs if i == 0 and j != end)

    print(f"Optimal sum of squared idle times: {solution.objective_value:.0f}")
    assignments: dict[int, list[int]] = {}
    for gate, first_flight in enumerate(starts, start=1):
        sequence = [first_flight]
        while sequence[-1] in successors:
            sequence.append(successors[sequence[-1]])
        assignments[gate] = sequence
        flight_numbers = ", ".join(str(flight) for flight in sequence)
        print(f"Gate {gate}: flights {flight_numbers}")

    if sorted(flight for sequence in assignments.values() for flight in sequence) != list(
        range(1, problem.number_of_flights + 1)
    ):
        raise RuntimeError("The solution does not assign every flight exactly once")

    visualize_assignment(problem, assignments, solution.objective_value)


if __name__ == "__main__":
    solve_paper_example()
