"""Plotting for aircraft-gate assignments (independent of any solver)."""

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from problem import AircraftGateProblem

PICTURES_DIR = Path(__file__).resolve().parent / "pictures"


def visualize_assignment(
    problem: AircraftGateProblem,
    assignments: dict[int, list[int]],
    objective_value: float,
) -> Path:
    """Save and display assigned flights as time intervals on one lane per gate."""
    fig, ax = plt.subplots(figsize=(12, max(4, 0.7 * problem.number_of_gates)))
    colors = plt.get_cmap("tab10")

    for gate in range(1, problem.number_of_gates + 1):
        y = gate - 1
        color = colors((gate - 1) % 10)
        ax.hlines(y, 0, problem.horizon, color="0.85", linewidth=1, zorder=0)

        for flight in assignments[gate]:
            arrival = problem.arrivals[flight - 1]
            departure = problem.departures[flight - 1]
            label = f"Gate {gate}" if flight == assignments[gate][0] else None
            if departure == arrival:
                ax.plot(
                    arrival,
                    y,
                    marker="|",
                    markersize=18,
                    color=color,
                    label=label,
                )
            else:
                ax.barh(
                    y,
                    departure - arrival,
                    left=arrival,
                    height=0.6,
                    color=color,
                    edgecolor="black",
                    label=label,
                )
            ax.text(
                (arrival + departure) / 2,
                y,
                f"F{flight}",
                ha="center",
                va="center",
                fontsize=9,
                zorder=2,
            )

    ax.set_xlim(0, problem.horizon)
    ax.set_ylim(-0.5, problem.number_of_gates - 0.5)
    ax.invert_yaxis()
    ax.set_yticks(
        range(problem.number_of_gates),
        [f"Gate {gate}" for gate in range(1, problem.number_of_gates + 1)],
    )
    ax.set_xlabel("Time units")
    ax.set_ylabel("Gate")
    ax.set_title(f"Aircraft-gate assignment (objective {objective_value:.0f})")
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="best", framealpha=0.5)
    fig.tight_layout()
    PICTURES_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = PICTURES_DIR / f"aircraft_gate_assignment_{timestamp}.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.show()
    return output_path
