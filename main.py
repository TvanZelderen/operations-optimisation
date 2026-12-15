"""Entry point: pick an instance, solve it with P3, print and plot the result.

SOURCE = "airport" runs P3 on the identical-gate relaxation of an airport
instance, then replays that plan on the real airport (sizes, buffers, pushback
blocking) in the simulator, on time and with sampled delays.
"""

from generate import generate_airport, generate_preset
from p3_solver import solve_p3
from problem import AircraftGateProblem, paper_example
from sampler import sample_realisation
from simulator import SimulationResult, simulate
from solution import Solution
from viz import visualize_assignment

# ---- Switches ---------------------------------------------------------------
SOURCE = "airport"  # "paper" = Appendix 1, "generated" = random, "airport" = replay
PRESET = "LH"     # generated only: size S/M/L + utilization U/N/H, e.g. "LH"
AIRPORT = "TN"    # airport only: size T/S/M/L + utilization U/N/H, e.g. "TN"
SEED = 1          # generated/airport: same seed gives the same instance
DELAY_SEED = 1    # airport only: seed for sampled delays; None = on time only
SHOW_PLOT = True
# -----------------------------------------------------------------------------

PAPER_EXAMPLE_OPTIMUM = 52


def main() -> None:
    if SOURCE == "airport":
        run_airport()
        return
    if SOURCE == "paper":
        problem = paper_example()
        title = "paper example"
    elif SOURCE == "generated":
        problem = generate_preset(PRESET, SEED)
        title = f"{PRESET} seed {SEED}"
    else:
        raise ValueError(
            f"SOURCE must be 'paper', 'generated' or 'airport', got {SOURCE!r}"
        )

    print(f"{title}: {problem.number_of_flights} flights, "
          f"{problem.number_of_gates} gates, horizon {problem.horizon:g}")
    solution = solve_p3(problem)
    objective = solution.objective(problem)

    if SOURCE == "paper" and abs(objective - PAPER_EXAMPLE_OPTIMUM) > 1e-6:
        raise AssertionError(
            f"paper example objective should be {PAPER_EXAMPLE_OPTIMUM}, got {objective:g}"
        )

    print(f"Sum of squared idle times: {objective:.0f}")
    for gate, flights in solution.assignments.items():
        print(f"Gate {gate}: flights {', '.join(map(str, flights))}")

    if SHOW_PLOT:
        visualize_assignment(problem, solution.assignments, objective)


def run_airport() -> None:
    """P3 on the identical-gate relaxation, replayed on the real airport."""
    problem, _ = generate_airport(AIRPORT, SEED)
    relaxed = problem.identical_gates()
    print(f"{AIRPORT} seed {SEED}: {problem.number_of_flights} flights, "
          f"gates {', '.join(problem.gate_labels)}, horizon {problem.horizon:g}")

    plan = solve_p3(relaxed)
    planned_objective = plan.objective(relaxed)
    print(f"\nP3 plan (identical gates), sum of squared idle: {planned_objective:.0f}")
    for gate, flights in plan.assignments.items():
        print(f"  {problem.gate_labels[gate - 1]}: flights {', '.join(map(str, flights))}")

    violations = plan.violations(problem)
    print(f"\nOn the real airport the plan breaks {len(violations)} rule(s):")
    for violation in violations:
        print(f"  {violation}")

    runs = [("on time", simulate(problem, plan))]
    if DELAY_SEED is not None:
        realisation = sample_realisation(problem, seed=DELAY_SEED)
        runs.append((f"delays seed {DELAY_SEED}", simulate(problem, plan, realisation)))
    for name, result in runs:
        print_replay(problem, plan, name, result)

    if SHOW_PLOT:
        visualize_assignment(relaxed, plan.assignments, planned_objective)


def print_replay(
    problem: AircraftGateProblem, plan: Solution, name: str, result: SimulationResult
) -> None:
    labels = problem.gate_labels
    planned = {j: k for k, flights in plan.assignments.items() for j in flights}
    size = dict(enumerate("SML", start=1))
    print(f"\nReplay {name}: objective {result.objective(problem):.0f} "
          f"(idle^2 + waiting), total wait {result.total_wait} blocks, "
          f"{len(result.reassigned(plan))} flight(s) moved")
    print("  flight size plan gate  arrive gate-in pushback wait")
    for j in range(problem.number_of_flights):
        flight_size = size[problem.flight_size[j]] if problem.flight_size else "-"
        print(f"  {j + 1:>6} {flight_size:>4} {labels[planned[j + 1] - 1]:>4} "
              f"{labels[result.gate[j] - 1]:>4} {result.actual_arrival[j]:>7} "
              f"{result.gate_in[j]:>7} {result.pushback[j]:>8} {result.waits[j]:>4}")


if __name__ == "__main__":
    main()
