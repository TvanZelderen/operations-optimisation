"""Event replay of a gate plan under realised (delayed) times.

The simulator steps through integer 5-minute blocks. In every block t:
  1. Pushbacks. A flight is ready at gate_in + turnaround. It may not start
     while a gate that blocks its gate is pushing back (that gate's window is
     [pushback, pushback + buffer)); it then waits a block. Within a block,
     decide a gate after the gates that block it, so when both are ready the
     one further out goes first. The gate becomes free at pushback + buffer.
  2. Arrivals join the apron queue, ordered by (actual arrival, flight).
  3. Each queued flight takes its planned gate if free, else the
     lowest-numbered free compatible gate, else keeps waiting.
Taxi-in is never blocked by a pushback. Gate closing times are ignored:
realised flights may overrun the horizon.

Realised times: arrival = max(0, arrival + arrival_delay) and
turnaround = max(1, departure - arrival + turnaround_delay).
"""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from problem import AircraftGateProblem
from solution import Solution

WAIT_WEIGHT = 1.0  # objective = realised sum of squared idle + WAIT_WEIGHT * waiting


@dataclass(frozen=True)
class Realisation:
    """Per-flight deviations from the schedule, in whole blocks (may be negative)."""

    arrival_delay: tuple[int, ...]
    turnaround_delay: tuple[int, ...]

    @classmethod
    def on_time(cls, problem: AircraftGateProblem) -> "Realisation":
        zeros = (0,) * problem.number_of_flights
        return cls(zeros, zeros)


@dataclass(frozen=True)
class SimulationResult:
    """What happened to each flight (index j-1)."""

    gate: tuple[int, ...]
    actual_arrival: tuple[int, ...]
    gate_in: tuple[int, ...]
    pushback: tuple[int, ...]

    @property
    def waits(self) -> tuple[int, ...]:
        """Apron waiting per flight: gate_in - actual_arrival."""
        return tuple(g - a for g, a in zip(self.gate_in, self.actual_arrival))

    @property
    def total_wait(self) -> int:
        return sum(self.waits)

    def reassigned(self, plan: Solution) -> tuple[int, ...]:
        """Flights not at their planned gate (unplanned ones included), ascending."""
        planned = _planned_gates(plan)
        return tuple(
            flight
            for flight, gate in enumerate(self.gate, start=1)
            if planned.get(flight) != gate
        )

    def solution(self, problem: AircraftGateProblem) -> Solution:
        """Gates actually used; every gate present, flights ordered by gate_in."""
        return Solution({
            gate: tuple(sorted(
                (j for j, used in enumerate(self.gate, start=1) if used == gate),
                key=lambda j: (self.gate_in[j - 1], j),
            ))
            for gate in range(1, problem.number_of_gates + 1)
        })

    def objective(self, problem: AircraftGateProblem) -> float:
        """Realised sum of squared idle + WAIT_WEIGHT * total_wait.

        Idle is computed from gate_in/pushback; a gate's final idle period is
        clipped at 0 when the last flight overruns the horizon.
        """
        idle_cost = self.solution(problem).objective(
            problem, arrivals=self.gate_in, departures=self.pushback
        )
        return idle_cost + WAIT_WEIGHT * self.total_wait


def simulate(
    problem: AircraftGateProblem,
    plan: Solution,
    realisation: Realisation | None = None,
) -> SimulationResult:
    """Replay `plan` under `realisation` (default: on time).

    Raises ValueError for non-integer flight times ("integer"), a realisation of
    the wrong length ("realisation"), a flight no gate accepts ("no compatible
    gate"), or a plan listing a flight twice or an unknown gate/flight ("plan").
    Unplanned flights are allowed: they wait on the apron.
    """
    realisation = realisation or Realisation.on_time(problem)
    _validate(problem, plan, realisation)
    flights, gates = problem.number_of_flights, problem.number_of_gates
    planned = _planned_gates(plan)
    buffer = problem.buffer

    arrival = [
        max(0, int(a) + d) for a, d in zip(problem.arrivals, realisation.arrival_delay)
    ]
    turnaround = [
        max(1, int(dep - arr) + d)
        for arr, dep, d in zip(
            problem.arrivals, problem.departures, realisation.turnaround_delay
        )
    ]
    blockers = _blockers(problem)  # gate -> gates whose pushback blocks it
    pushback_order = _pushback_order(blockers, gates)

    gate_of = [0] * flights
    gate_in = [0] * flights
    pushback = [0] * flights
    occupant: dict[int, int | None] = {k: None for k in range(1, gates + 1)}
    free_from = {k: int(problem.gate_open[k - 1]) for k in range(1, gates + 1)}
    push_start: dict[int, int | None] = {k: None for k in range(1, gates + 1)}

    by_arrival = sorted(range(1, flights + 1), key=lambda j: (arrival[j - 1], j))
    next_arrival = 0
    queue: list[int] = []
    departed = 0
    deadline = _deadline(arrival, turnaround, buffer, gates)

    t = 0
    while departed < flights:
        if t > deadline:
            raise RuntimeError("simulation did not finish; check blocking data")

        # 1. Pushbacks, gates further out first.
        for k in pushback_order:
            j = occupant[k]
            if j is None or gate_in[j - 1] + turnaround[j - 1] > t:
                continue
            if any(
                push_start[h] is not None and push_start[h] <= t < push_start[h] + buffer[h - 1]
                for h in blockers[k]
            ):
                continue
            pushback[j - 1] = t
            push_start[k] = t
            occupant[k] = None
            free_from[k] = t + buffer[k - 1]
            departed += 1

        # 2. Arrivals join the apron queue.
        while next_arrival < flights and arrival[by_arrival[next_arrival] - 1] == t:
            queue.append(by_arrival[next_arrival])
            next_arrival += 1

        # 3. Queued flights take a gate.
        waiting: list[int] = []
        for j in queue:
            free = [
                k for k in range(1, gates + 1)
                if occupant[k] is None and t >= free_from[k]
                and problem.compatible[j - 1][k - 1]
            ]
            if not free:
                waiting.append(j)
                continue
            k = planned[j] if planned.get(j) in free else free[0]
            gate_of[j - 1], gate_in[j - 1], occupant[k] = k, t, j
        queue = waiting
        t += 1

    return SimulationResult(
        gate=tuple(gate_of),
        actual_arrival=tuple(arrival),
        gate_in=tuple(gate_in),
        pushback=tuple(pushback),
    )


def _planned_gates(plan: Solution) -> dict[int, int]:
    return {
        flight: gate for gate, flights in plan.assignments.items() for flight in flights
    }


def _validate(
    problem: AircraftGateProblem, plan: Solution, realisation: Realisation
) -> None:
    times = problem.arrivals + problem.departures + problem.gate_open
    if any(not float(t).is_integer() for t in times):
        raise ValueError("simulator needs integer times (5-minute blocks)")
    flights = problem.number_of_flights
    if (len(realisation.arrival_delay), len(realisation.turnaround_delay)) != (
        flights, flights
    ):
        raise ValueError("realisation must hold one delay per flight")
    for j, row in enumerate(problem.compatible, start=1):
        if not any(row):
            raise ValueError(f"flight {j} has no compatible gate")
    seen: set[int] = set()
    for gate, gate_flights in plan.assignments.items():
        if not 1 <= gate <= problem.number_of_gates:
            raise ValueError(f"plan uses unknown gate {gate}")
        for j in gate_flights:
            if not 1 <= j <= flights:
                raise ValueError(f"plan uses unknown flight {j}")
            if j in seen:
                raise ValueError(f"plan lists flight {j} twice")
            seen.add(j)


def _blockers(problem: AircraftGateProblem) -> dict[int, list[int]]:
    blockers: dict[int, list[int]] = {k: [] for k in range(1, problem.number_of_gates + 1)}
    for h, blocked in enumerate(problem.pushback_blocks, start=1):
        for k in blocked:
            blockers[k].append(h)
    return blockers


def _pushback_order(blockers: dict[int, list[int]], gates: int) -> list[int]:
    """Gates ordered so that every gate comes after the gates that block it."""
    sorter = TopologicalSorter({k: blockers[k] for k in range(1, gates + 1)})
    try:
        return list(sorter.static_order())
    except CycleError as error:
        raise ValueError("pushback_blocks must not contain a cycle") from error


def _deadline(
    arrival: list[int], turnaround: list[int], buffer: tuple[int, ...], gates: int
) -> int:
    """Generous upper bound on the last pushback, to stop runaway loops."""
    if not arrival:
        return 0
    slack = (max(buffer, default=0) + 1) * (gates + 1) * len(arrival)
    return max(arrival) + sum(turnaround) + slack
