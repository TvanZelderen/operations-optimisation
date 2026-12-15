import pytest

from generate import generate, generate_preset
from p3_solver import solve_p3
from problem import AircraftGateProblem, paper_example
from solution import Solution


def test_paper_example_optimum_is_52():
    problem = paper_example()
    solution = solve_p3(problem)
    assert solution.is_feasible(problem)
    assert solution.objective(problem) == pytest.approx(52)


def test_solution_referee_catches_violations():
    problem = paper_example()
    broken = Solution({1: (1, 2), 2: (3, 4, 7, 9), 3: (3, 6, 10)})
    violations = broken.violations(problem)
    assert any("overlaps" in v for v in violations)
    assert any("not assigned" in v for v in violations)


def test_generator_is_reproducible_and_seed_sensitive():
    assert generate_preset("SN", seed=1) == generate_preset("SN", seed=1)
    assert generate_preset("SN", seed=1) != generate_preset("SN", seed=2)


@pytest.mark.parametrize("preset", ["SU", "SN", "SH"])
def test_generated_instances_solve_to_feasible_solutions(preset):
    problem = generate_preset(preset, seed=0)
    solution = solve_p3(problem)
    assert solution.is_feasible(problem)


# --- Edge cases -------------------------------------------------------------

def sparse_problem() -> AircraftGateProblem:
    """8 flights that never overlap, 20 gates: far fewer flights than gates."""
    arrivals = [10 * i for i in range(8)]
    return AircraftGateProblem.homogeneous(
        arrivals, [a + 5 for a in arrivals], number_of_gates=20, horizon=100
    )


def overfilled_problem() -> AircraftGateProblem:
    """4 flights on the ground at the same time, only 3 gates (Property 1 violated)."""
    return AircraftGateProblem.homogeneous(
        [0, 1, 2, 3], [10, 10, 10, 10], number_of_gates=3, horizon=20
    )


def test_sparse_problem_can_be_constructed():
    problem = sparse_problem()
    assert (problem.number_of_flights, problem.number_of_gates) == (8, 20)


def test_sparse_problem_is_rejected_by_p3_with_clear_message():
    # P3 as implemented needs at least one flight per gate. Whether it *should*
    # instead leave gates empty is an open modelling question.
    with pytest.raises(ValueError, match="at least one flight per gate"):
        solve_p3(sparse_problem())


def test_overfilled_problem_can_be_constructed():
    problem = overfilled_problem()
    assert (problem.number_of_flights, problem.number_of_gates) == (4, 3)


def test_overfilled_problem_is_rejected_with_clear_message():
    with pytest.raises(ValueError, match="simultaneous"):
        solve_p3(overfilled_problem())


def test_max_simultaneous_flights():
    assert overfilled_problem().max_simultaneous_flights == 4
    assert sparse_problem().max_simultaneous_flights == 1
    assert paper_example().max_simultaneous_flights == 3  # fits exactly in 3 gates
    # Back-to-back flights (arrival == previous departure) do not overlap.
    back_to_back = AircraftGateProblem.homogeneous([0, 5], [5, 10], 1, 10)
    assert back_to_back.max_simultaneous_flights == 1


# --- P3 on an airport: relax, solve, replay ------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p3_plan_for_relaxed_airport_replays_on_the_real_one(seed):
    from generate import generate_airport
    from simulator import simulate

    problem, _ = generate_airport("TN", seed=seed)
    plan = solve_p3(problem.identical_gates())
    result = simulate(problem, plan)
    assert len(result.gate) == problem.number_of_flights
    assert all(problem.compatible[j][k - 1] for j, k in enumerate(result.gate))
    assert result.objective(problem) >= plan.objective(problem.identical_gates())
