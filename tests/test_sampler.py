from statistics import NormalDist, mean

import pytest

from problem import AircraftGateProblem, paper_example
from sampler import DELAY_SD_BLOCKS, MAX_DELAY_BLOCKS, sample_realisation


def many_flights() -> AircraftGateProblem:
    return AircraftGateProblem.homogeneous([0] * 5000, [5] * 5000, 1, horizon=10)


def test_sigma_puts_90_percent_within_one_block():
    d = NormalDist(0, DELAY_SD_BLOCKS)
    assert d.cdf(1) - d.cdf(-1) == pytest.approx(0.90, abs=1e-9)


def test_cap_is_one_hour():
    assert MAX_DELAY_BLOCKS == 12


def test_same_seed_same_realisation():
    problem = paper_example()
    assert sample_realisation(problem, seed=1) == sample_realisation(problem, seed=1)
    assert sample_realisation(problem, seed=1) != sample_realisation(problem, seed=2)


def test_one_delay_per_flight_for_arrival_and_turnaround():
    r = sample_realisation(paper_example(), seed=0)
    assert len(r.arrival_delay) == len(r.turnaround_delay) == 10


def test_delays_are_whole_blocks_within_the_cap():
    r = sample_realisation(many_flights(), seed=0, sd=50)
    delays = r.arrival_delay + r.turnaround_delay
    assert all(isinstance(d, int) and -12 <= d <= 12 for d in delays)
    assert 12 in delays and -12 in delays


def test_delay_distribution_matches_sigma():
    r = sample_realisation(many_flights(), seed=0)
    delays = r.arrival_delay + r.turnaround_delay
    assert abs(mean(delays)) < 0.05
    d = NormalDist(0, DELAY_SD_BLOCKS)
    expected_on_time = d.cdf(0.5) - d.cdf(-0.5)  # rounds to 0, about 0.59
    assert delays.count(0) / len(delays) == pytest.approx(expected_on_time, abs=0.03)
