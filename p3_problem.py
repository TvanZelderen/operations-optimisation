"""Input data and idle-time calculations for the aircraft-gate problem."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AircraftGateProblem:
    arrivals: tuple[float, ...]
    departures: tuple[float, ...]
    number_of_gates: int
    horizon: float

    def __post_init__(self) -> None:
        arrivals = tuple(self.arrivals)
        departures = tuple(self.departures)
        object.__setattr__(self, "arrivals", arrivals)
        object.__setattr__(self, "departures", departures)

        if len(arrivals) != len(departures):
            raise ValueError("arrivals and departures must have the same length")
        if isinstance(self.number_of_gates, bool) or not isinstance(
            self.number_of_gates, int
        ):
            raise TypeError("number_of_gates must be an integer")
        if self.number_of_gates < 1:
            raise ValueError("number_of_gates must be positive")
        if len(arrivals) < self.number_of_gates:
            raise ValueError("P3 requires at least one flight per gate")
        if not isfinite(self.horizon) or self.horizon < 0:
            raise ValueError("horizon must be a finite, non-negative number")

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
    return AircraftGateProblem(
        arrivals=tuple(arrival for arrival, _ in flights),
        departures=tuple(departure for _, departure in flights),
        number_of_gates=3,
        horizon=30,
    )
