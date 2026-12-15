"""Random instance generator for identical-gate problems, after Bolat (2001).

Each gate is filled as a chain (idle gap, flight, idle gap, flight, ...) until
the horizon is reached, so every generated instance is feasible by construction.
The chain construction is our reading of the paper's recipe, not stated in it.
"""

import random
from dataclasses import dataclass

from problem import LARGE, MEDIUM, SMALL, AircraftGateProblem
from solution import Solution

# Time unit is 5 minutes. Ground times are uniform integers, as in the paper.
GROUND_TIMES = (15, 36)

SIZES = {"S": 5, "M": 10, "L": 20}  # number of gates
UTILIZATION = {  # (horizon, (min idle, max idle)) between consecutive flights
    "H": (150, (0, 6)),
    "N": (199, (7, 15)),
    "U": (288, (16, 35)),
}


def generate(
    number_of_gates: int,
    horizon: int,
    idle_range: tuple[int, int],
    ground_range: tuple[int, int] = GROUND_TIMES,
    seed: int | None = None,
) -> AircraftGateProblem:
    """Generate one identical-gate instance; the same seed gives the same instance."""
    rng = random.Random(seed)
    flights: list[tuple[int, int]] = []
    for _ in range(number_of_gates):
        time = rng.randint(*idle_range)
        while True:
            departure = time + rng.randint(*ground_range)
            if departure > horizon:
                break
            flights.append((time, departure))
            time = departure + rng.randint(*idle_range)
    flights.sort()  # by arrival, then departure
    return AircraftGateProblem.homogeneous(
        arrivals=[arrival for arrival, _ in flights],
        departures=[departure for _, departure in flights],
        number_of_gates=number_of_gates,
        horizon=horizon,
    )


def generate_preset(name: str, seed: int | None = None) -> AircraftGateProblem:
    """Paper-style set, e.g. 'SH' = small and high-utilized, 'LU' = large, under."""
    size, utilization = name.upper()
    horizon, idle_range = UTILIZATION[utilization]
    return generate(SIZES[size], horizon, idle_range, seed=seed)


# ---- Airports with piers, gate sizes, buffers and pushback blocking ----------
#
# Gates sit on piers of at most 6. Position 1 is at the terminal end, 6 at the
# taxiway end; a pushback at position p blocks departures at p-1 and p-2.

PIERS = {"T": 1, "S": 1, "M": 3, "L": 4}  # number of piers per airport size
PIER_LAYOUT = (SMALL, SMALL, MEDIUM, MEDIUM, LARGE, LARGE)  # gate size by position
# Tiny airport: half a pier and a 4-hour day, close to the paper's Appendix 1
# example (10 flights, 3 gates).
TINY_LAYOUT = (SMALL, MEDIUM, LARGE)
TINY_HORIZON = 48  # blocks
PIER_NAMES = "ABCDEFGH"
BLOCKING_REACH = 2  # gates further in that a pushback blocks
GATE_BUFFER = {SMALL: 0, MEDIUM: 1, LARGE: 1}  # blocks; also the pushback window
TURNAROUND_BLOCKS = {SMALL: 5, MEDIUM: 8, LARGE: 18}  # 25, 40, 90 minutes
FLIGHT_MIX = {SMALL: 0.3, MEDIUM: 0.5, LARGE: 0.2}


@dataclass(frozen=True)
class Airport:
    """Gate data of an airport: one entry per gate, numbered pier by pier."""

    labels: tuple[str, ...]
    sizes: tuple[int, ...]
    buffer: tuple[int, ...]
    pushback_blocks: tuple[tuple[int, ...], ...]


def build_airport(
    piers: int, blocking: bool = True, layout: tuple[int, ...] = PIER_LAYOUT
) -> Airport:
    """Lay out `piers` identical piers (A, B, ...) of `layout` gates."""
    labels, sizes, blocks = [], [], []
    for pier in range(piers):
        first = pier * len(layout) + 1  # gate number of position 1
        for position, size in enumerate(layout, start=1):
            labels.append(f"{PIER_NAMES[pier]}{position}")
            sizes.append(size)
            reach = range(max(1, position - BLOCKING_REACH), position)
            pushes_back = blocking and GATE_BUFFER[size] > 0
            blocks.append(
                tuple(sorted((first + p - 1 for p in reach), reverse=True))
                if pushes_back else ()
            )
    return Airport(
        labels=tuple(labels),
        sizes=tuple(sizes),
        buffer=tuple(GATE_BUFFER[size] for size in sizes),
        pushback_blocks=tuple(blocks),
    )


def generate_airport(
    name: str, seed: int | None = None
) -> tuple[AircraftGateProblem, Solution]:
    """Airport instance, e.g. 'MN' = medium airport (3 piers), normal utilization.

    Sizes: T = tiny (3 gates S/M/L, 4-hour day), S = 1 pier, M = 3, L = 4.

    Returns the problem and the plan it was built from, which is feasible by
    construction (sizes, buffers and pushback blocking), so a feasible
    assignment is known to exist. The small airport ('S') has no blocking.
    """
    size, utilization = name.upper()
    horizon, idle_range = UTILIZATION[utilization]
    if size == "T":
        horizon = TINY_HORIZON
        airport = build_airport(PIERS[size], layout=TINY_LAYOUT)
    else:
        airport = build_airport(PIERS[size], blocking=size != "S")
    rng = random.Random(seed)

    flights: list[tuple[int, int, int, int]] = []  # (arrival, departure, gate, size)
    for gate, gate_size in enumerate(airport.sizes, start=1):
        buffer = airport.buffer[gate - 1]
        fitting = [s for s in FLIGHT_MIX if s <= gate_size]
        time = rng.randint(*idle_range)
        while True:
            flight_size = rng.choices(fitting, [FLIGHT_MIX[s] for s in fitting])[0]
            departure = time + TURNAROUND_BLOCKS[flight_size]
            # Arrive later until the departure clashes with no pushback window.
            while departure <= horizon and _blocked(airport, flights, gate, departure):
                time += 1
                departure += 1
            if departure > horizon:
                break
            flights.append((time, departure, gate, flight_size))
            time = departure + max(buffer, rng.randint(*idle_range))

    flights.sort()  # by arrival, then departure, then gate
    gates = len(airport.sizes)
    problem = AircraftGateProblem(
        arrivals=tuple(f[0] for f in flights),
        departures=tuple(f[1] for f in flights),
        gate_open=(0,) * gates,
        gate_close=(horizon,) * gates,
        compatible=tuple(
            tuple(f[3] <= gate_size for gate_size in airport.sizes) for f in flights
        ),
        horizon=horizon,
        buffer=airport.buffer,
        pushback_blocks=airport.pushback_blocks,
        flight_size=tuple(f[3] for f in flights),
        gate_size=airport.sizes,
        gate_labels=airport.labels,
    )
    plan = Solution({
        gate: tuple(j for j, f in enumerate(flights, start=1) if f[2] == gate)
        for gate in range(1, gates + 1)
    })
    return problem, plan


def _blocked(
    airport: Airport,
    flights: list[tuple[int, int, int, int]],
    gate: int,
    departure: int,
) -> bool:
    """Would a departure at `gate` clash with a pushback window, either way?"""
    for _, other_departure, other_gate, _ in flights:
        # The other gate pushes back over this departure.
        if gate in airport.pushback_blocks[other_gate - 1] and (
            other_departure <= departure
            < other_departure + airport.buffer[other_gate - 1]
        ):
            return True
        # This gate pushes back over the other departure.
        if other_gate in airport.pushback_blocks[gate - 1] and (
            departure <= other_departure < departure + airport.buffer[gate - 1]
        ):
            return True
    return False
