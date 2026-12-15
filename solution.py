"""Solver-independent solution type, with its own objective and feasibility check."""

from collections.abc import Iterable, Sequence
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

    def idle_times(
        self,
        problem: AircraftGateProblem,
        arrivals: Sequence[float] | None = None,
        departures: Sequence[float] | None = None,
    ) -> list[float]:
        """All N + M idle periods, including those of empty gates.

        arrivals/departures override the scheduled times (e.g. realised gate-in
        and pushback times from the simulator). A gate's final idle period is
        clipped at 0 when its last flight overruns the gate's closing time.
        """
        arrivals = problem.arrivals if arrivals is None else arrivals
        departures = problem.departures if departures is None else departures
        idle: list[float] = []
        for gate in range(1, problem.number_of_gates + 1):
            opens = problem.gate_open[gate - 1]
            closes = problem.gate_close[gate - 1]
            previous_end = opens
            for flight in self.assignments.get(gate, ()):
                idle.append(arrivals[flight - 1] - previous_end)
                previous_end = departures[flight - 1]
            idle.append(max(0, closes - previous_end))
        return idle

    def objective(
        self,
        problem: AircraftGateProblem,
        arrivals: Sequence[float] | None = None,
        departures: Sequence[float] | None = None,
    ) -> float:
        """Sum of squared idle times (the objective of P3 and P5)."""
        return sum(t * t for t in self.idle_times(problem, arrivals, departures))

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
                if previous is not None:
                    arrival = problem.arrivals[flight - 1]
                    free_at = problem.departures[previous - 1]
                    if arrival < free_at:
                        problems.append(
                            f"gate {gate}: flight {flight} overlaps flight {previous}"
                        )
                    elif arrival < free_at + problem.buffer[gate - 1]:
                        problems.append(
                            f"gate {gate}: flight {flight} arrives within buffer "
                            f"after flight {previous}"
                        )
                previous = flight

        for flight in range(1, problem.number_of_flights + 1):
            if flight not in seen:
                problems.append(f"flight {flight} is not assigned")
        problems.extend(self._pushback_conflicts(problem))
        return problems

    def _pushback_conflicts(self, problem: AircraftGateProblem) -> list[str]:
        """A pushback at gate k blocks departures at pushback_blocks[k] meanwhile."""
        conflicts: list[str] = []
        for gate, blocked_gates in enumerate(problem.pushback_blocks, start=1):
            window = problem.buffer[gate - 1]
            if window <= 0:
                continue
            for pusher in self.assignments.get(gate, ()):
                if not 1 <= pusher <= problem.number_of_flights:
                    continue
                start = problem.departures[pusher - 1]
                for other_gate in blocked_gates:
                    for other in self.assignments.get(other_gate, ()):
                        if not 1 <= other <= problem.number_of_flights:
                            continue
                        if start <= problem.departures[other - 1] < start + window:
                            conflicts.append(
                                f"flight {other} at gate {other_gate} pushes back "
                                f"while flight {pusher} at gate {gate} pushes back"
                            )
        return conflicts

    def is_feasible(self, problem: AircraftGateProblem) -> bool:
        return not self.violations(problem)
