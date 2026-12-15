"""Solver-independent binary linear model for Bolat's aircraft-gate P3."""

from dataclasses import dataclass
from typing import Hashable, Literal

from problem import AircraftGateProblem


@dataclass(frozen=True)
class BinaryVariable:
    key: Hashable
    name: str
    objective_coefficient: float
    upper_bound: float = 1.0


@dataclass(frozen=True)
class LinearConstraint:
    name: str
    coefficients: tuple[tuple[Hashable, float], ...]
    sense: Literal["==", "<=", ">="]
    rhs: float


@dataclass(frozen=True)
class BinaryLinearModel:
    name: str
    variables: tuple[BinaryVariable, ...]
    constraints: tuple[LinearConstraint, ...]
    objective_sense: Literal["minimize", "maximize"] = "minimize"


def build_p3_model(problem: AircraftGateProblem) -> BinaryLinearModel:
    """Create the solver-neutral P3 formulation from problem data."""
    if not problem.is_homogeneous:
        raise ValueError("P3 requires identical gates; use P5 for heterogeneous gates")
    if problem.number_of_flights < problem.number_of_gates:
        raise ValueError("P3 requires at least one flight per gate")
    if problem.max_simultaneous_flights > problem.number_of_gates:
        raise ValueError(
            f"infeasible: {problem.max_simultaneous_flights} flights are "
            f"simultaneous on the ground but only {problem.number_of_gates} gates exist"
        )
    end = problem.number_of_flights + 1
    idle_periods = problem.idle_periods
    variables = tuple(
        BinaryVariable(
            key=(i, j),
            name=f"Y[{i},{j}]",
            objective_coefficient=0.0 if idle_periods[i, j] is None
            else idle_periods[i, j] ** 2,
            upper_bound=0.0 if idle_periods[i, j] is None else 1.0,
        )
        for i in range(problem.number_of_flights + 1)
        for j in range(i + 1, end + 1)
    )
    variable_keys = tuple(variable.key for variable in variables)
    constraints: list[LinearConstraint] = [
        LinearConstraint(
            name="total_idle_periods",
            coefficients=tuple((key, 1.0) for key in variable_keys),
            sense="==",
            rhs=problem.number_of_flights + problem.number_of_gates,
        ),
        LinearConstraint(
            name="first_flights",
            coefficients=tuple(
                ((0, j), 1.0) for j in range(1, problem.number_of_flights + 1)
            ),
            sense=">=",
            rhs=problem.number_of_gates,
        ),
        LinearConstraint(
            name="last_flights",
            coefficients=tuple(
                ((i, end), 1.0) for i in range(1, problem.number_of_flights + 1)
            ),
            sense=">=",
            rhs=problem.number_of_gates,
        ),
    ]

    for j in range(1, problem.number_of_flights + 1):
        constraints.append(
            LinearConstraint(
                name=f"one_predecessor[{j}]",
                coefficients=tuple(((i, j), 1.0) for i in range(j)),
                sense="==",
                rhs=1.0,
            )
        )
    for i in range(1, problem.number_of_flights + 1):
        constraints.append(
            LinearConstraint(
                name=f"one_successor[{i}]",
                coefficients=tuple(
                    ((i, j), 1.0) for j in range(i + 1, end + 1)
                ),
                sense="==",
                rhs=1.0,
            )
        )

    return BinaryLinearModel(
        name="AircraftGateAssignment_P3",
        variables=variables,
        constraints=tuple(constraints),
    )
