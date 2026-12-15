import pytest

from generate import (
    TURNAROUND_BLOCKS,
    build_airport,
    generate_airport,
    generate_preset,
)
from problem import LARGE, MEDIUM, SMALL

AIRPORT_PRESETS = ("TH", "TN", "TU", "SH", "SN", "SU", "MH", "MN", "MU", "LH", "LN", "LU")


@pytest.mark.parametrize(
    "preset",
    ("SH", "SN", "SU", "MH", "MN", "MU", "LH", "LN", "LU"),
)
def test_generated_preset_has_more_flights_than_gates(preset: str) -> None:
    problem = generate_preset(preset, seed=1)

    assert problem.number_of_flights >= problem.number_of_gates + 1


# --- Airports -----------------------------------------------------------------

@pytest.mark.parametrize(("size", "labels"), [
    ("S", ["A1", "A2", "A3", "A4", "A5", "A6"]),
    ("M", [f"{p}{i}" for p in "ABC" for i in range(1, 7)]),
    ("L", [f"{p}{i}" for p in "ABCD" for i in range(1, 7)]),
])
def test_airport_sizes_have_piers_of_six(size, labels):
    problem, _ = generate_airport(size + "N", seed=0)
    assert list(problem.gate_labels) == labels


def test_gates_grow_toward_the_taxiway_and_bigger_gates_need_a_buffer():
    airport = build_airport(piers=2)
    assert airport.sizes == (SMALL, SMALL, MEDIUM, MEDIUM, LARGE, LARGE) * 2
    assert airport.buffer == (0, 0, 1, 1, 1, 1) * 2


def test_pushback_blocks_two_gates_further_in_on_the_same_pier():
    blocks = dict(zip(build_airport(piers=2).labels, build_airport(piers=2).pushback_blocks))
    assert blocks["A1"] == ()
    assert blocks["A2"] == ()  # small gate: no pushback window
    assert blocks["A3"] == (2, 1)
    assert blocks["A6"] == (5, 4)
    assert blocks["B1"] == ()  # pier B starts at gate 7; nothing crosses piers
    assert blocks["B3"] == (8, 7)


def test_small_airport_has_no_blocking():
    problem, _ = generate_airport("SN", seed=0)
    assert all(blocked == () for blocked in problem.pushback_blocks)
    assert problem.buffer == (0, 0, 1, 1, 1, 1)


@pytest.mark.parametrize("preset", AIRPORT_PRESETS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_generated_airport_has_a_feasible_plan(preset, seed):
    problem, plan = generate_airport(preset, seed=seed)
    assert plan.violations(problem) == []


@pytest.mark.parametrize("preset", AIRPORT_PRESETS)
def test_turnaround_follows_aircraft_size(preset):
    problem, _ = generate_airport(preset, seed=0)
    for arrival, departure, size in zip(
        problem.arrivals, problem.departures, problem.flight_size
    ):
        assert departure - arrival == TURNAROUND_BLOCKS[size]


@pytest.mark.parametrize("preset", AIRPORT_PRESETS)
def test_flights_fit_gates_of_their_size_or_larger(preset):
    problem, _ = generate_airport(preset, seed=0)
    for flight_size, row in zip(problem.flight_size, problem.compatible):
        assert row == tuple(flight_size <= gate_size for gate_size in problem.gate_size)


def test_all_aircraft_sizes_occur_at_a_medium_airport():
    problem, _ = generate_airport("MN", seed=0)
    assert set(problem.flight_size) == {SMALL, MEDIUM, LARGE}


def test_airport_generator_is_reproducible_and_seed_sensitive():
    assert generate_airport("MN", seed=1) == generate_airport("MN", seed=1)
    assert generate_airport("MN", seed=1) != generate_airport("MN", seed=2)


def test_airport_times_are_whole_blocks_within_the_horizon():
    problem, _ = generate_airport("LH", seed=0)
    times = problem.arrivals + problem.departures
    assert all(isinstance(t, int) for t in times)
    assert all(0 <= t <= problem.horizon for t in times)


def test_tiny_airport_is_half_a_pier_with_blocking():
    problem, _ = generate_airport("TN", seed=0)
    assert problem.gate_labels == ("A1", "A2", "A3")
    assert problem.gate_size == (SMALL, MEDIUM, LARGE)
    assert problem.buffer == (0, 1, 1)
    assert problem.pushback_blocks == ((), (1,), (2, 1))
    assert problem.horizon == 48


@pytest.mark.parametrize("preset", ["TH", "TN"])
def test_tiny_airport_is_close_to_the_paper_example_size(preset):
    sizes = [generate_airport(preset, seed=s)[0].number_of_flights for s in range(20)]
    assert all(4 <= n <= 25 for n in sizes)
