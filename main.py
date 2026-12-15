"""Entry point: pick an instance, solve it with P3, print and plot the result."""

from generate import generate_preset
from p3_solver import solve_p3
from problem import paper_example
from viz import visualize_assignment

# ---- Switches ---------------------------------------------------------------
SOURCE = "generated"  # "paper" = Appendix 1 example, "generated" = random instance
PRESET = "SH"     # generated only: size S/M/L + utilization U/N/H, e.g. "LH"
SEED = 1          # generated only: same seed gives the same instance
SHOW_PLOT = True
# -----------------------------------------------------------------------------

PAPER_EXAMPLE_OPTIMUM = 52


def main() -> None:
    if SOURCE == "paper":
        problem = paper_example()
        title = "paper example"
    elif SOURCE == "generated":
        problem = generate_preset(PRESET, SEED)
        title = f"{PRESET} seed {SEED}"
    else:
        raise ValueError(f"SOURCE must be 'paper' or 'generated', got {SOURCE!r}")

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


if __name__ == "__main__":
    main()
