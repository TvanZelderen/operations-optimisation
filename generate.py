"""Random instance generator for identical-gate problems, after Bolat (2001).

Each gate is filled as a chain (idle gap, flight, idle gap, flight, ...) until
the horizon is reached, so every generated instance is feasible by construction.
The chain construction is our reading of the paper's recipe, not stated in it.
"""

import random

from problem import AircraftGateProblem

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
