"""Event replay of a gate plan under realised (delayed) times. Interface only.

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

TODO: implement `simulate` and the SimulationResult methods
(tests/test_simulator.py is marked xfail until then).
"""

from dataclasses import dataclass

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
        raise NotImplementedError

    @property
    def total_wait(self) -> int:
        raise NotImplementedError

    def reassigned(self, plan: Solution) -> tuple[int, ...]:
        """Flights not at their planned gate (unplanned ones included), ascending."""
        raise NotImplementedError

    def solution(self, problem: AircraftGateProblem) -> Solution:
        """Gates actually used; every gate present, flights ordered by gate_in."""
        raise NotImplementedError

    def objective(self, problem: AircraftGateProblem) -> float:
        """Realised sum of squared idle + WAIT_WEIGHT * total_wait.

        Idle is computed from gate_in/pushback; a gate's final idle period is
        clipped at 0 when the last flight overruns the horizon.
        """
        raise NotImplementedError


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
    raise NotImplementedError
