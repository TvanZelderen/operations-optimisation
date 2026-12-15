"""Input data and idle-time calculations for the aircraft-gate problem."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

# Aircraft and gate size classes. A flight fits any gate of its own size or larger.
SMALL, MEDIUM, LARGE = 1, 2, 3
SIZES = (SMALL, MEDIUM, LARGE)


@dataclass(frozen=True)
class AircraftGateProblem:
    """Static aircraft-gate assignment instance (Bolat, eqs. 28-30 notation).

    Flights are sorted by arrival and numbered 1..N (index j-1 in the tuples).
    Gate k (1..M) is usable between gate_open[k-1] and gate_close[k-1].
    compatible[j-1][k-1] is the paper's P[j, k].

    Extensions beyond the paper (all optional; the defaults reproduce it):
    buffer[k-1]: blocks a gate needs between a departure and the next arrival
        (taxi-in / pushback). It is also the length of gate k's pushback window.
    pushback_blocks[k-1]: gates whose aircraft cannot push back while gate k is
        pushing back, i.e. during [departure, departure + buffer[k-1]).
    flight_size, gate_size: size classes (SMALL/MEDIUM/LARGE), or () if unknown.
    gate_labels: display names such as "A3"; default "1".."M".
    """

    arrivals: tuple[float, ...]
    departures: tuple[float, ...]
    gate_open: tuple[float, ...]  # B_k
    gate_close: tuple[float, ...]  # F_k
    compatible: tuple[tuple[bool, ...], ...]  # P[j, k]
    horizon: float
    buffer: tuple[int, ...] = ()
    pushback_blocks: tuple[tuple[int, ...], ...] = ()
    flight_size: tuple[int, ...] = ()
    gate_size: tuple[int, ...] = ()
    gate_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        arrivals = tuple(self.arrivals)
        departures = tuple(self.departures)
        gate_open = tuple(self.gate_open)
        gate_close = tuple(self.gate_close)
        compatible = tuple(tuple(row) for row in self.compatible)
        object.__setattr__(self, "arrivals", arrivals)
        object.__setattr__(self, "departures", departures)
        object.__setattr__(self, "gate_open", gate_open)
        object.__setattr__(self, "gate_close", gate_close)
        object.__setattr__(self, "compatible", compatible)
        self._normalise_extensions(len(gate_open), len(arrivals))

        if len(arrivals) != len(departures):
            raise ValueError("arrivals and departures must have the same length")
        if not gate_open:
            raise ValueError("at least one gate is required")
        if len(gate_open) != len(gate_close):
            raise ValueError("gate_open and gate_close must have the same length")
        if not isfinite(self.horizon) or self.horizon < 0:
            raise ValueError("horizon must be a finite, non-negative number")
        for gate, (opens, closes) in enumerate(
            zip(gate_open, gate_close, strict=True), start=1
        ):
            if not (0 <= opens <= closes <= self.horizon):
                raise ValueError(
                    f"gate {gate} must satisfy 0 <= open <= close <= horizon"
                )
        if len(compatible) != len(arrivals) or any(
            len(row) != len(gate_open) for row in compatible
        ):
            raise ValueError("compatible must be a flights x gates matrix")

        for flight, (arrival, departure) in enumerate(
            zip(arrivals, departures, strict=True), start=1
        ):
            if not isfinite(arrival) or not isfinite(departure):
                raise ValueError(f"flight {flight} times must be finite numbers")
            if arrival < 0 or departure < arrival or departure > self.horizon:
                raise ValueError(
                    f"flight {flight} must satisfy "
                    "0 <= arrival <= departure <= horizon"
                )
            if flight > 1 and arrival < arrivals[flight - 2]:
                raise ValueError("flights must be sorted by non-decreasing arrival time")

    def _normalise_extensions(self, gates: int, flights: int) -> None:
        """Fill in defaults for the optional fields and validate them."""
        buffer = tuple(self.buffer) or (0,) * gates
        if len(buffer) != gates or any(b < 0 for b in buffer):
            raise ValueError("buffer must hold one non-negative value per gate")

        blocks = tuple(tuple(row) for row in self.pushback_blocks) or ((),) * gates
        if len(blocks) != gates:
            raise ValueError("pushback_blocks must hold one entry per gate")
        for gate, blocked in enumerate(blocks, start=1):
            if any(not 1 <= other <= gates or other == gate for other in blocked):
                raise ValueError(f"pushback_blocks of gate {gate} names an invalid gate")

        flight_size = tuple(self.flight_size)
        gate_size = tuple(self.gate_size)
        if flight_size and len(flight_size) != flights:
            raise ValueError("flight_size must be empty or hold one size per flight")
        if gate_size and len(gate_size) != gates:
            raise ValueError("gate_size must be empty or hold one size per gate")
        if any(size not in SIZES for size in flight_size + gate_size):
            raise ValueError("sizes must be SMALL, MEDIUM or LARGE")

        labels = tuple(self.gate_labels) or tuple(str(k) for k in range(1, gates + 1))
        if len(labels) != gates or len(set(labels)) != gates:
            raise ValueError("gate_labels must hold one unique label per gate")

        object.__setattr__(self, "buffer", buffer)
        object.__setattr__(self, "pushback_blocks", blocks)
        object.__setattr__(self, "flight_size", flight_size)
        object.__setattr__(self, "gate_size", gate_size)
        object.__setattr__(self, "gate_labels", labels)

    @classmethod
    def homogeneous(
        cls,
        arrivals: Sequence[float],
        departures: Sequence[float],
        number_of_gates: int,
        horizon: float,
    ) -> "AircraftGateProblem":
        """Identical gates: all open for the whole horizon, all flights allowed."""
        if isinstance(number_of_gates, bool) or not isinstance(number_of_gates, int):
            raise TypeError("number_of_gates must be an integer")
        if number_of_gates < 1:
            raise ValueError("number_of_gates must be positive")
        return cls(
            arrivals=tuple(arrivals),
            departures=tuple(departures),
            gate_open=(0.0,) * number_of_gates,
            gate_close=(float(horizon),) * number_of_gates,
            compatible=((True,) * number_of_gates,) * len(arrivals),
            horizon=horizon,
        )

    def identical_gates(self) -> "AircraftGateProblem":
        """Relaxation for P3: same flights, identical gates.

        Drops gate windows, compatibility, buffers and pushback blocking; keeps
        sizes and labels as labels only. A plan for the relaxation can then be
        checked or replayed on the real problem.
        """
        gates = self.number_of_gates
        return AircraftGateProblem(
            arrivals=self.arrivals,
            departures=self.departures,
            gate_open=(0,) * gates,
            gate_close=(self.horizon,) * gates,
            compatible=((True,) * gates,) * self.number_of_flights,
            horizon=self.horizon,
            flight_size=self.flight_size,
            gate_size=self.gate_size,
            gate_labels=self.gate_labels,
        )

    @property
    def number_of_gates(self) -> int:
        return len(self.gate_open)

    @property
    def is_homogeneous(self) -> bool:
        return (
            all(opens == 0 for opens in self.gate_open)
            and all(closes == self.horizon for closes in self.gate_close)
            and all(all(row) for row in self.compatible)
        )

    @property
    def max_simultaneous_flights(self) -> int:
        """Most flights on the ground at once (Property 1 of the paper).

        Intervals are half-open: a flight arriving exactly when another departs
        does not overlap it, matching the I[i, j] feasibility rule.
        """
        return max(
            (
                sum(
                    1
                    for i, (arrival, departure) in enumerate(
                        zip(self.arrivals, self.departures)
                    )
                    if arrival <= time and (time < departure or i == j)
                )
                for j, time in enumerate(self.arrivals)
            ),
            default=0,
        )

    @property
    def number_of_flights(self) -> int:
        return len(self.arrivals)

    @property
    def idle_periods(self) -> dict[tuple[int, int], float | None]:
        """Return upper-triangular I[i, j]; None marks an infeasible sequence."""
        end = self.number_of_flights + 1
        periods: dict[tuple[int, int], float | None] = {}
        for i in range(self.number_of_flights + 1):
            for j in range(i + 1, end + 1):
                if i == 0 and j == end:
                    idle_time = self.horizon
                elif i == 0:
                    idle_time = self.arrivals[j - 1]
                elif j == end:
                    idle_time = self.horizon - self.departures[i - 1]
                else:
                    gap = self.arrivals[j - 1] - self.departures[i - 1]
                    idle_time = gap if gap >= 0 else None
                periods[i, j] = idle_time
        return periods

    def format_idle_time_matrix(self) -> str:
        """Format the upper triangle of I[i, j] for display."""
        end = self.number_of_flights + 1
        periods = self.idle_periods
        lines = [
            "Upper-triangular idle-time matrix I[i, j] (Z = infeasible):",
            f"{'i/j':>5}" + "".join(f"{j:>6}" for j in range(end + 1)),
        ]
        for i in range(end):
            row = []
            for j in range(end + 1):
                if j <= i:
                    value = ""
                else:
                    idle_time = periods[i, j]
                    value = "Z" if idle_time is None else f"{idle_time:g}"
                row.append(f"{value:>6}")
            lines.append(f"{i:>5}" + "".join(row))
        return "\n".join(lines)


def paper_example() -> AircraftGateProblem:
    """Return the 10-flight, 3-gate example in the paper's Appendix 1."""
    flights = (
        (2, 7),
        (2, 5),
        (2, 8),
        (7, 13),
        (9, 16),
        (10, 22),
        (15, 21),
        (18, 28),
        (23, 28),
        (24, 28),
    )
    return AircraftGateProblem.homogeneous(
        arrivals=tuple(arrival for arrival, _ in flights),
        departures=tuple(departure for _, departure in flights),
        number_of_gates=3,
        horizon=30,
    )
