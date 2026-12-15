"""Simulator behaviour. The simulator is not implemented yet: every test here
is a strict xfail on NotImplementedError. Once `simulate` exists, a test that
passes is reported as XPASS (strict: the run fails) and a wrong answer as a
real failure. Remove `pytestmark` when simulator.py is done.

Time is in 5-minute blocks; see simulator.py for the event rules.
"""

from dataclasses import replace

import pytest

from problem import AircraftGateProblem, paper_example
from simulator import Realisation, simulate
from solution import Solution

pytestmark = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="simulator not implemented yet"
)


# --- On-time replay -----------------------------------------------------------

PAPER_PLAN = Solution({1: (1, 5, 8), 2: (2, 4, 7, 9), 3: (3, 6, 10)})  # P3 optimum


def test_on_time_replay_reproduces_plan():
    problem = paper_example()
    result = simulate(problem, PAPER_PLAN)
    assert result.gate == (1, 2, 3, 2, 1, 3, 2, 1, 2, 3)
    assert result.gate_in == problem.arrivals
    assert result.pushback == problem.departures
    assert result.total_wait == 0
    assert result.reassigned(PAPER_PLAN) == ()
    assert result.solution(problem) == PAPER_PLAN
    assert result.objective(problem) == pytest.approx(52)


def test_non_integer_times_are_rejected():
    problem = AircraftGateProblem.homogeneous([0.5], [2], 1, 10)
    with pytest.raises(ValueError, match="integer"):
        simulate(problem, Solution({1: (1,)}))


def test_realisation_length_must_match_flights():
    with pytest.raises(ValueError, match="realisation"):
        simulate(paper_example(), PAPER_PLAN, Realisation((0,), (0,)))


# --- Delays and buffers -------------------------------------------------------
# Flight 1 (0-5), flight 2 (5-8), horizon 20. One gate: plan {1: (1, 2)};
# two gates: plan {1: (1, 2), 2: ()}.

def two_flights(gates=1, buffer=None):
    problem = AircraftGateProblem.homogeneous((0, 5), (5, 8), gates, horizon=20)
    if buffer is not None:
        problem = replace(problem, buffer=buffer)
    plan = Solution({1: (1, 2), **{k: () for k in range(2, gates + 1)}})
    return problem, plan


def delays(arrival=(0, 0), turnaround=(0, 0)):
    return Realisation(tuple(arrival), tuple(turnaround))


def test_late_arrival_makes_next_flight_wait():
    problem, plan = two_flights()
    result = simulate(problem, plan, delays(arrival=(2, 0)))
    assert result.pushback == (7, 10)
    assert result.waits == (0, 2)
    assert result.gate == (1, 1)
    assert result.objective(problem) == 2**2 + 0**2 + 10**2 + 2  # 106


def test_late_arrival_moves_next_flight_to_free_gate():
    problem, plan = two_flights(gates=2)
    result = simulate(problem, plan, delays(arrival=(2, 0)))
    assert result.gate == (1, 2)
    assert result.waits == (0, 0)
    assert result.reassigned(plan) == (2,)


def test_early_arrival_waits_for_gate():
    problem, plan = two_flights()
    result = simulate(problem, plan, delays(arrival=(0, -2)))
    assert result.actual_arrival == (0, 3)
    assert result.gate_in == (0, 5)
    assert result.waits == (0, 2)
    assert result.pushback == (5, 8)


def test_long_turnaround_makes_next_flight_wait():
    problem, plan = two_flights()
    result = simulate(problem, plan, delays(turnaround=(1, 0)))
    assert result.pushback == (6, 9)
    assert result.waits == (0, 1)


def test_buffer_delays_next_flight():
    problem, plan = two_flights(buffer=(1,))
    result = simulate(problem, plan)
    assert result.gate_in == (0, 6)
    assert result.waits == (0, 1)
    assert result.pushback == (5, 9)


def test_zero_buffer_allows_back_to_back():
    problem, plan = two_flights(buffer=(0,))
    result = simulate(problem, plan)
    assert result.gate_in == (0, 5)
    assert result.waits == (0, 0)


def test_buffer_is_per_gate():
    problem, plan = two_flights(gates=2, buffer=(1, 0))
    result = simulate(problem, plan)
    assert result.gate == (1, 2)
    assert result.waits == (0, 0)
    assert result.reassigned(plan) == (2,)


def test_arrival_before_zero_is_clamped():
    problem, plan = two_flights()
    result = simulate(problem, plan, delays(arrival=(-3, 0)))
    assert result.actual_arrival == (0, 5)
    assert result.gate_in[0] == 0


def test_turnaround_never_below_one_block():
    problem, plan = two_flights()
    result = simulate(problem, plan, delays(turnaround=(-10, 0)))
    assert result.pushback[0] == 1


def test_overrun_past_horizon_has_zero_end_idle():
    problem = AircraftGateProblem.homogeneous((0,), (8,), 1, horizon=10)
    result = simulate(problem, Solution({1: (1,)}), delays((0,), (5,)))
    assert result.pushback == (13,)
    assert result.objective(problem) == 0


# --- Apron --------------------------------------------------------------------

def test_overfilled_flight_waits_on_apron():
    problem = AircraftGateProblem.homogeneous((0, 1, 2, 3), (10,) * 4, 3, horizon=20)
    plan = Solution({1: (1,), 2: (2,), 3: (3,)})  # flight 4 has no gate
    result = simulate(problem, plan)
    assert result.gate[3] == 1
    assert result.gate_in[3] == 10
    assert result.waits == (0, 0, 0, 7)
    assert result.pushback[3] == 17
    assert result.reassigned(plan) == (4,)
    # Gate 1: idle 0, 0, 3; gate 2: 1, 10; gate 3: 2, 10; plus 7 waiting.
    assert result.objective(problem) == (0 + 0 + 9) + (1 + 100) + (4 + 100) + 7


def test_apron_queue_is_first_come_first_served():
    problem = AircraftGateProblem.homogeneous((0, 1, 2), (10, 4, 5), 1, horizon=20)
    result = simulate(problem, Solution({1: (1,)}))
    assert result.gate_in == (0, 10, 13)
    assert result.waits == (0, 9, 11)


def test_flight_without_compatible_gate_is_rejected():
    problem = replace(
        AircraftGateProblem.homogeneous([0], [5], 1, 10), compatible=((False,),)
    )
    with pytest.raises(ValueError, match="no compatible gate"):
        simulate(problem, Solution({1: ()}))


def test_plan_with_duplicate_flight_is_rejected():
    with pytest.raises(ValueError, match="plan"):
        simulate(paper_example(), Solution({1: (1, 5), 2: (1,), 3: ()}))


def test_reassignment_respects_compatibility():
    # Flight 2 is planned at gate 1, which is still busy. Gate 2 is free but
    # does not fit flight 2, so flight 2 waits for gate 1.
    problem = replace(
        AircraftGateProblem.homogeneous((0, 3), (5, 8), 2, horizon=20),
        compatible=((True, True), (True, False)),
    )
    result = simulate(problem, Solution({1: (1, 2), 2: ()}))
    assert result.gate == (1, 1)
    assert result.waits == (0, 2)


# --- Pushback blocking --------------------------------------------------------
# Gates on one pier, gate number = position; lower is closer to the terminal.
# A pushback at gate k blocks pushbacks at k-1 and k-2 during its window.

def pier(departures, gates, buffer, blocks, plan):
    problem = AircraftGateProblem.homogeneous(
        [0] * len(departures), departures, gates, horizon=20
    )
    problem = replace(problem, buffer=buffer, pushback_blocks=blocks)
    return problem, Solution(plan)


def test_pushback_further_out_goes_first_and_delays_the_one_further_in():
    problem, plan = pier((5, 5), 2, (1, 1), ((), (1,)), {1: (1,), 2: (2,)})
    result = simulate(problem, plan)
    assert result.pushback == (6, 5)


def test_blocking_reaches_two_gates():
    problem, plan = pier((5, 5), 3, (1, 1, 1), ((), (1,), (2, 1)),
                         {1: (1,), 2: (), 3: (2,)})
    assert simulate(problem, plan).pushback == (6, 5)


def test_blocking_does_not_reach_three_gates():
    problem, plan = pier((5, 5), 4, (1, 1, 1, 1), ((), (1,), (2, 1), (3, 2)),
                         {1: (1,), 2: (), 3: (), 4: (2,)})
    assert simulate(problem, plan).pushback == (5, 5)


def test_gate_without_buffer_does_not_block():
    problem, plan = pier((5, 5), 2, (0, 0), ((), (1,)), {1: (1,), 2: (2,)})
    assert simulate(problem, plan).pushback == (5, 5)


def test_taxi_in_is_allowed_during_a_pushback():
    # Gate 2 pushes back at 5; flight 2 taxis into gate 1 at 5 regardless.
    problem = replace(
        AircraftGateProblem.homogeneous((0, 5), (5, 9), 2, horizon=20),
        buffer=(0, 1), pushback_blocks=((), (1,)),
    )
    result = simulate(problem, Solution({1: (2,), 2: (1,)}))
    assert result.gate_in == (0, 5)
    assert result.waits == (0, 0)


def test_blocked_pushback_delays_the_next_flight_at_that_gate():
    # Flight 1 at gate 1 is held to 6 by gate 2's pushback; flight 3, planned
    # at gate 1 for 5, waits a block. Gate 2 is in its buffer until 6.
    problem = replace(
        AircraftGateProblem.homogeneous((0, 0, 5), (5, 5, 8), 2, horizon=20),
        buffer=(0, 1), pushback_blocks=((), (1,)),
    )
    result = simulate(problem, Solution({1: (1, 3), 2: (2,)}))
    assert result.pushback[:2] == (6, 5)
    assert result.gate_in[2] == 6
    assert result.waits[2] == 1
