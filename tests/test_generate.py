import pytest

from generate import generate_preset


@pytest.mark.parametrize(
    "preset",
    ("SH", "SN", "SU", "MH", "MN", "MU", "LH", "LN", "LU"),
)
def test_generated_preset_has_more_flights_than_gates(preset: str) -> None:
    problem = generate_preset(preset, seed=1)

    assert problem.number_of_flights >= problem.number_of_gates + 1
