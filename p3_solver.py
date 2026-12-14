"""Gurobi adapter and runnable entry point for the P3 paper example."""

from dataclasses import dataclass
from typing import Hashable

from gurobipy import GRB, Model, quicksum

from p3_model import BinaryLinearModel, build_p3_model
from problem import paper_example
from solution import Solution
from viz import visualize_assignment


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

    active_arcs = [arc for arc, value in solution.variable_values.items() if value > 0.5]
    result = Solution.from_arcs(problem, active_arcs)

    violations = result.violations(problem)
    if violations:
        raise RuntimeError(f"Extracted solution is infeasible: {violations}")
    recomputed = result.objective(problem)
    if abs(recomputed - solution.objective_value) > 1e-6:
        raise AssertionError(
            f"model objective {solution.objective_value:g} != "
            f"recomputed objective {recomputed:g}"
        )

    print(f"Optimal sum of squared idle times: {recomputed:.0f}")
    for gate, sequence in result.assignments.items():
        print(f"Gate {gate}: flights {', '.join(map(str, sequence))}")

    visualize_assignment(problem, result.assignments, solution.objective_value)


if __name__ == "__main__":
    solve_paper_example()
