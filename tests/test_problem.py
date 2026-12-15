from dataclasses import replace

import pytest

from problem import LARGE, SMALL, AircraftGateProblem, paper_example


def test_extensions_default_to_the_paper_model():
    problem = paper_example()
    assert problem.buffer == (0, 0, 0)
    assert problem.pushback_blocks == ((), (), ())
    assert problem.flight_size == ()
    assert problem.gate_size == ()
    assert problem.gate_labels == ("1", "2", "3")


def test_buffer_length_must_match_gates():
    with pytest.raises(ValueError, match="buffer"):
        replace(paper_example(), buffer=(1,))


def test_negative_buffer_is_rejected():
    with pytest.raises(ValueError, match="buffer"):
        replace(paper_example(), buffer=(0, -1, 0))


def test_pushback_blocks_must_name_other_existing_gates():
    with pytest.raises(ValueError, match="pushback_blocks"):
        replace(paper_example(), pushback_blocks=((), (4,), ()))
    with pytest.raises(ValueError, match="pushback_blocks"):
        replace(paper_example(), pushback_blocks=((), (2,), ()))


def test_sizes_must_match_counts_and_classes():
    with pytest.raises(ValueError, match="flight_size"):
        replace(paper_example(), flight_size=(SMALL,))
    with pytest.raises(ValueError, match="gate_size"):
        replace(paper_example(), gate_size=(LARGE,))
    with pytest.raises(ValueError, match="sizes"):
        replace(paper_example(), gate_size=(1, 2, 7))


def test_gate_labels_must_be_unique():
    with pytest.raises(ValueError, match="gate_labels"):
        replace(paper_example(), gate_labels=("A1", "A1", "A2"))


def test_extensions_do_not_change_homogeneity():
    # P3 ignores buffers and blocking; its own referee check catches the result.
    problem = replace(AircraftGateProblem.homogeneous([0], [5], 2, 10), buffer=(1, 1))
    assert problem.is_homogeneous


def test_identical_gates_relaxation_keeps_flights_and_drops_gate_rules():
    from generate import generate_airport

    problem, _ = generate_airport("TN", seed=0)
    relaxed = problem.identical_gates()
    assert relaxed.is_homogeneous
    assert (relaxed.arrivals, relaxed.departures) == (problem.arrivals, problem.departures)
    assert relaxed.buffer == (0, 0, 0)
    assert relaxed.pushback_blocks == ((), (), ())
    assert relaxed.gate_labels == problem.gate_labels
