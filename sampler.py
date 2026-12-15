"""Seeded sampling of realised delays for the simulator."""

import random
from statistics import NormalDist

from problem import AircraftGateProblem
from simulator import Realisation

# 90% of deviations within 5 minutes (one block): P(|X| <= 1) = 0.9.
DELAY_SD_BLOCKS = 1 / NormalDist().inv_cdf(0.95)  # ~0.608 blocks
MAX_DELAY_BLOCKS = 12  # one hour


def sample_realisation(
    problem: AircraftGateProblem,
    seed: int | None = None,
    sd: float = DELAY_SD_BLOCKS,
    cap: int = MAX_DELAY_BLOCKS,
) -> Realisation:
    """Normal deviations for arrival and turnaround, rounded to whole blocks.

    All arrival delays are drawn before all turnaround delays, so a given seed
    keeps its arrival delays if the turnaround model changes.
    """
    rng = random.Random(seed)

    def draw() -> int:
        return max(-cap, min(cap, round(rng.gauss(0, sd))))

    arrival = tuple(draw() for _ in range(problem.number_of_flights))
    turnaround = tuple(draw() for _ in range(problem.number_of_flights))
    return Realisation(arrival, turnaround)
