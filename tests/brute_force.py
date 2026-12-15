"""Exhaustive reference optimum for tiny instances (test oracle, not a solver).

Tries every flight -> gate assignment, keeps those the referee accepts and
returns the lowest objective. Every rule added to Solution.violations is
picked up automatically. Only use it for gates ** flights up to ~1e5.
"""

from itertools import product

from problem import AircraftGateProblem
from solution import Solution


def brute_force(problem: AircraftGateProblem) -> Solution | None:
    """Best feasible solution, or None if no feasible assignment exists."""
    gates = range(1, problem.number_of_gates + 1)
    if problem.number_of_gates ** problem.number_of_flights > 1e5:
        raise ValueError("instance too large for brute force")
    best: Solution | None = None
    best_value = float("inf")
    for choice in product(gates, repeat=problem.number_of_flights):
        candidate = Solution({
            gate: tuple(j for j, k in enumerate(choice, start=1) if k == gate)
            for gate in gates
        })  # flights are numbered by arrival, so each tuple is chronological
        if candidate.is_feasible(problem):
            value = candidate.objective(problem)
            if value < best_value:
                best, best_value = candidate, value
    return best


def brute_force_optimum(problem: AircraftGateProblem) -> float | None:
    best = brute_force(problem)
    return None if best is None else best.objective(problem)
