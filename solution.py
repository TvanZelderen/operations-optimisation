"""Solver-independent solution type, with its own objective and feasibility check."""

from collections.abc import Iterable
from dataclasses import dataclass

from problem import AircraftGateProblem


@dataclass(frozen=True)
class Solution:
    """Gate k (1..M) -> flights (1..N) served there, in chronological order."""

    assignments: dict[int, tuple[int, ...]]

    @classmethod
    def from_arcs(
        cls, problem: AircraftGateProblem, arcs: Iterable[tuple[int, int]]
    ) -> "Solution":
        """Build from the active Y[i, j] arcs of P3 (identical gates).

        Gates are identical, so chains are numbered in order of their first flight.
        """
        end = problem.number_of_flights + 1
        successors: dict[int, int] = {}
        starts: list[int] = []
        for i, j in arcs:
            if i == 0 and j != end:
                starts.append(j)
            elif i != 0 and j != end:
                successors[i] = j

        assignments: dict[int, tuple[int, ...]] = {}
        for gate, first in enumerate(sorted(starts), start=1):
            chain = [first]
            while chain[-1] in successors:
                chain.append(successors[chain[-1]])
            assignments[gate] = tuple(chain)
        # Gates left empty (P3 never uses them) still exist in the solution.
        for gate in range(len(assignments) + 1, problem.number_of_gates + 1):
            assignments[gate] = ()
        return cls(assignments)

    def idle_times(self, problem: AircraftGateProblem) -> list[float]:
        """All N + M idle periods, including those of empty gates."""
        idle: list[float] = []
        for gate in range(1, problem.number_of_gates + 1):
            opens = problem.gate_open[gate - 1]
            closes = problem.gate_close[gate - 1]
            previous_end = opens
            for flight in self.assignments.get(gate, ()):
                idle.append(problem.arrivals[flight - 1] - previous_end)
                previous_end = problem.departures[flight - 1]
            idle.append(closes - previous_end)
        return idle

    def objective(self, problem: AircraftGateProblem) -> float:
        """Sum of squared idle times (the objective of P3 and P5)."""
        return sum(t * t for t in self.idle_times(problem))

    def violations(self, problem: AircraftGateProblem) -> list[str]:
        """Human-readable list of broken rules; empty means feasible."""
        problems: list[str] = []
        gates = range(1, problem.number_of_gates + 1)
        for gate in self.assignments:
            if gate not in gates:
                problems.append(f"gate {gate} does not exist")

        seen: dict[int, int] = {}
        for gate in gates:
            previous = None
            for flight in self.assignments.get(gate, ()):
                if not 1 <= flight <= problem.number_of_flights:
                    problems.append(f"gate {gate}: unknown flight {flight}")
                    continue
                if flight in seen:
                    problems.append(
                        f"flight {flight} assigned to gates {seen[flight]} and {gate}"
                    )
                seen[flight] = gate
                if not problem.compatible[flight - 1][gate - 1]:
                    problems.append(f"flight {flight} not allowed at gate {gate}")
                if problem.arrivals[flight - 1] < problem.gate_open[gate - 1]:
                    problems.append(f"flight {flight} arrives before gate {gate} opens")
                if problem.departures[flight - 1] > problem.gate_close[gate - 1]:
                    problems.append(f"flight {flight} departs after gate {gate} closes")
                if previous is not None and (
                    problem.arrivals[flight - 1] < problem.departures[previous - 1]
                ):
                    problems.append(
                        f"gate {gate}: flight {flight} overlaps flight {previous}"
                    )
                previous = flight

        for flight in range(1, problem.number_of_flights + 1):
            if flight not in seen:
                problems.append(f"flight {flight} is not assigned")
        return problems

    def is_feasible(self, problem: AircraftGateProblem) -> bool:
        return not self.violations(problem)
