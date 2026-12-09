"""Gurobi adapter and runnable entry point for the P3 paper example."""

from dataclasses import dataclass
from typing import Hashable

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
    for gate, first_flight in enumerate(starts, start=1):
        sequence = [first_flight]
        while sequence[-1] in successors:
            sequence.append(successors[sequence[-1]])
        flight_numbers = ", ".join(str(flight) for flight in sequence)
        print(f"Gate {gate}: flights {flight_numbers}")


if __name__ == "__main__":
    solve_paper_example()
