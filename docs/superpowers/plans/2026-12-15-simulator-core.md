# Simulator Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replay a gate plan (from P3, P5 or GA) against realised arrival and turnaround times, with per-gate buffers and an apron queue, and score the outcome.

**Architecture:** Three pieces, randomness isolated: `sampler.py` (seeded: problem -> `Realisation` of integer delays), `simulator.py` (pure and deterministic: problem + plan + realisation -> `SimulationResult`), and scoring on the result (realised idle² + waiting). The simulator steps through integer 5-minute blocks. The referee (`Solution.violations`) learns the gate buffer rule first, so plans and replays are judged by the same rules.

**Tech Stack:** Python 3.14, stdlib only (`dataclasses`, `random`, `statistics`), pytest via `uv run pytest`.

**Spec:** `~/.claude/handovers/bolat-gate-assignment/updates/2026-12-15T1533-simulator-design.md` (decisions section).

## Status (2026-12-15)

Scope changed: tests, problem data and generator first; the simulator itself is left to implement.

- Done: Task 1 (buffer field and referee rule), plus pushback blocking (`pushback_blocks`, referee rule), sizes and gate labels on the problem, the airport generator (`generate_airport`), and Task 5 (sampler).
- Tests written, strict xfail until implemented: Tasks 2–4 in `tests/test_simulator.py`, extended with pushback-blocking and compatibility cases. `simulator.py` holds the interface and the event rules in its docstring.
- New: `tests/test_scenarios.py` (every solver × scenario, P3 limits as strict xfail, P5/GA skipped until `p5_solver.solve_p5` / `ga_solver.solve_ga` exist) and `tests/brute_force.py` (oracle).
- ~~Remaining: implement `simulate` and the `SimulationResult` methods, add the `Solution.idle_times` time override, then delete `pytestmark` in `tests/test_simulator.py`.~~ Done the same day, along with the tiny airport preset ("T") and the P3 relax-solve-replay run in `main.py`.

## Global Constraints

- Time unit is one 5-minute block; all simulator times are integers.
- Gate buffer is 0 or 1 block; the buffer counts as idle time in the objective.
- Waiting weight `WAIT_WEIGHT = 1`: objective = realised sum of squared idle + 1 × total apron waiting.
- Apron policy: planned gate if free, else lowest-numbered free compatible gate, else wait; queue is FIFO by (actual arrival, flight number).
- Delay noise: normal, 90% within 1 block, so sigma = `1 / NormalDist().inv_cdf(0.95)` ≈ 0.608 blocks; rounded to whole blocks; clipped to [-12, 12].
- Changes to `problem.py` are additive with defaults: the teammate is building P5 on it, and P3 and the paper example must keep working unchanged.
- No Gurobi imports in simulator or sampler tests.
- Out of scope: pushback blocking between gates on a pier, aircraft sizes and piers, the solver scenario suite, the brute-force check.

## Review Focus

- A flight with no compatible gate would wait forever: `simulate` must raise `ValueError` up front (Task 4).
- Delays that push a pushback past the horizon must give an end idle of 0, not a squared negative (Task 3).
- An early arrival before t = 0 must be clamped to 0 (Task 3).
- A large negative turnaround delay must leave a turnaround of at least 1 block (Task 3).
- Non-integer flight times (allowed in `AircraftGateProblem`) must raise `ValueError` in `simulate`, not silently never fire (Task 2).

---

### Task 1: Gate buffer in the problem and the referee

**Files:**
- Modify: `problem.py` (add field, validate in `__post_init__`)
- Modify: `solution.py` (`violations`)
- Create: `tests/test_problem.py`
- Modify: `tests/test_solution.py`

**Interfaces:**
- Produces: `AircraftGateProblem.buffer: tuple[int, ...]`, one entry per gate, default `()` normalised to all zeros. A flight may enter gate k only at or after the previous flight's departure + `buffer[k-1]`.
- Produces: violation message `"gate {k}: flight {j} arrives within buffer after flight {i}"`.

- [ ] **Step 1: Write the failing tests**

`tests/test_problem.py`:
```python
def test_buffer_defaults_to_zero_per_gate():
    assert paper_example().buffer == (0, 0, 0)

def test_buffer_length_must_match_gates():
    with pytest.raises(ValueError, match="buffer"):
        replace(paper_example(), buffer=(1,))

def test_negative_buffer_is_rejected():
    with pytest.raises(ValueError, match="buffer"):
        replace(paper_example(), buffer=(0, -1, 0))
```

`tests/test_solution.py` (one gate, horizon 10, `buffer=(1,)` via `dataclasses.replace`):
```python
def test_flight_inside_buffer_is_reported():
    # arrivals (0, 5), departures (5, 8)
    assert "gate 1: flight 2 arrives within buffer after flight 1" in solution.violations(problem)
    assert not any("overlaps" in v for v in solution.violations(problem))

def test_gap_equal_to_buffer_is_feasible():
    # arrivals (0, 6), departures (5, 8)
    assert solution.violations(problem) == []
    assert solution.objective(problem) == 0**2 + 1**2 + 2**2  # buffer counts as idle
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_problem.py tests/test_solution.py -v`
Expected: FAIL (`replace()` gets an unexpected keyword `buffer`)

- [ ] **Step 3: Implement**

`problem.py`: append `buffer: tuple[int, ...] = ()` as the last dataclass field (after `horizon`, so the existing constructor calls keep working). In `__post_init__`, turn an empty tuple into `(0,) * number_of_gates`; raise `ValueError` mentioning "buffer" if the length differs from the number of gates or any entry is negative. Leave `is_homogeneous` and `homogeneous()` unchanged: a P3 run on a buffered problem should fail loudly at the existing referee check in `solve_p3`.

`solution.py`: in `violations`, after the overlap check, add an `elif` for `departure[previous] <= arrival[flight] < departure[previous] + buffer[gate]`.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest`
Expected: all PASS (the existing ~20 tests plus the 5 new ones)

- [ ] **Step 5: Commit**

```bash
git add problem.py solution.py tests/test_problem.py tests/test_solution.py
git commit -m "Add per-gate buffer to problem and referee"
```

---

### Task 2: Simulator skeleton: an on-time replay reproduces the plan

**Files:**
- Create: `simulator.py`
- Modify: `solution.py` (`idle_times` and `objective` accept time overrides)
- Create: `tests/test_simulator.py`

**Interfaces:**
- Consumes: `AircraftGateProblem.buffer` (Task 1), `Solution`.
- Produces:
```python
WAIT_WEIGHT = 1.0

@dataclass(frozen=True)
class Realisation:
    arrival_delay: tuple[int, ...]      # per flight, blocks, may be negative
    turnaround_delay: tuple[int, ...]   # per flight, blocks, may be negative
    @classmethod
    def on_time(cls, problem: AircraftGateProblem) -> "Realisation": ...

@dataclass(frozen=True)
class SimulationResult:
    gate: tuple[int, ...]             # per flight (index j-1), gate used
    actual_arrival: tuple[int, ...]
    gate_in: tuple[int, ...]
    pushback: tuple[int, ...]
    @property
    def waits(self) -> tuple[int, ...]: ...        # gate_in - actual_arrival
    @property
    def total_wait(self) -> int: ...
    def reassigned(self, plan: Solution) -> tuple[int, ...]: ...  # flights not at their planned gate, incl. unplanned, ascending
    def solution(self, problem: AircraftGateProblem) -> Solution: ...  # every gate present, flights ordered by gate_in
    def objective(self, problem: AircraftGateProblem) -> float: ...   # realised idle² + WAIT_WEIGHT * total_wait

def simulate(problem: AircraftGateProblem, plan: Solution,
             realisation: Realisation | None = None) -> SimulationResult: ...
```
- Produces: `Solution.idle_times(problem, arrivals=None, departures=None)` and `Solution.objective(problem, arrivals=None, departures=None)`. Overrides replace the problem's times; the final idle per gate is clipped at 0.

- [ ] **Step 1: Write the failing tests**

Paper example with the P3 optimum as the plan, `PLAN = Solution({1: (1, 5, 8), 2: (2, 4, 7, 9), 3: (3, 6, 10)})`:
```python
def test_on_time_replay_reproduces_plan():
    result = simulate(problem, PLAN)
    assert result.gate == (1, 2, 3, 2, 1, 3, 2, 1, 2, 3)
    assert result.gate_in == problem.arrivals
    assert result.pushback == problem.departures
    assert result.total_wait == 0
    assert result.reassigned(PLAN) == ()
    assert result.solution(problem) == PLAN
    assert result.objective(problem) == pytest.approx(52)

def test_non_integer_times_are_rejected():
    problem = AircraftGateProblem.homogeneous([0.5], [2], 1, 10)
    with pytest.raises(ValueError, match="integer"):
        simulate(problem, Solution({1: (1,)}))

def test_realisation_length_must_match_flights():
    with pytest.raises(ValueError, match="realisation"):
        simulate(problem, PLAN, Realisation((0,), (0,)))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_simulator.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'simulator'`

- [ ] **Step 3: Implement `simulate` in `simulator.py`**

This loop is the core. Later tasks only add tests, so implement all of it here:
```
actual_arrival[j] = max(0, arrival[j] + arrival_delay[j])
turnaround[j]     = max(1, departure[j] - arrival[j] + turnaround_delay[j])
planned_gate[j]   = gate in plan, or None if unplanned
free_from[k] = gate_open[k]; occupant[k] = None; queue = []
for t = 0, 1, 2, ... until every flight has pushed back:
    1. gates whose occupant's pushback == t: occupant = None, free_from = t + buffer[k]
    2. flights with actual_arrival == t join the queue; keep it sorted by (actual_arrival, flight)
    3. for each queued flight in order:
         free = gates with occupant None, t >= free_from[k], compatible[j][k]
         take planned_gate if in free, else min(free), else keep waiting
         on take: gate_in = t, pushback = t + turnaround, occupant = flight, leave queue
```
Ignore `gate_close`: realised flights may overrun the horizon.

Build the `Solution` override in `solution.py` so that `SimulationResult.objective` is `result.solution(problem).objective(problem, gate_in, pushback) + WAIT_WEIGHT * total_wait`.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add simulator.py solution.py tests/test_simulator.py
git commit -m "Add deterministic gate simulator with on-time replay"
```

---

### Task 3: Delays and buffers in the replay

**Files:**
- Modify: `tests/test_simulator.py`
- Modify: `simulator.py` only if a test exposes a gap in Task 2's loop

**Interfaces:**
- Consumes: `simulate`, `Realisation`, `SimulationResult` (Task 2); `buffer` (Task 1).

Fixture `two_flights(gates, buffer=None)`: homogeneous, arrivals `(0, 5)`, departures `(5, 8)`, horizon 20. With 1 gate the plan is `{1: (1, 2)}`; with 2 gates it is `{1: (1, 2), 2: ()}`.

- [ ] **Step 1: Write the tests**

| Test | Gates / buffer | Realisation (arrival, turnaround) | Assertions |
|---|---|---|---|
| `test_late_arrival_makes_next_flight_wait` | 1 / (0,) | `(2, 0), (0, 0)` | `pushback == (7, 10)`, `waits == (0, 2)`, `gate == (1, 1)`, `objective == 2² + 0² + 10² + 2 == 106` |
| `test_late_arrival_moves_next_flight_to_free_gate` | 2 / (0, 0) | `(2, 0), (0, 0)` | `gate == (1, 2)`, `waits == (0, 0)`, `reassigned(plan) == (2,)` |
| `test_early_arrival_waits_for_gate` | 1 / (0,) | `(0, -2), (0, 0)` | `actual_arrival == (0, 3)`, `gate_in == (0, 5)`, `waits == (0, 2)`, `pushback == (5, 8)` |
| `test_long_turnaround_makes_next_flight_wait` | 1 / (0,) | `(0, 0), (1, 0)` | `pushback == (6, 9)`, `waits == (0, 1)` |
| `test_buffer_delays_next_flight` | 1 / (1,) | on time | `gate_in == (0, 6)`, `waits == (0, 1)`, `pushback == (5, 9)` |
| `test_zero_buffer_allows_back_to_back` | 1 / (0,) | on time | `gate_in == (0, 5)`, `waits == (0, 0)` |
| `test_buffer_is_per_gate` | 2 / (1, 0) | on time | `gate == (1, 2)`, `waits == (0, 0)`, `reassigned(plan) == (2,)` |
| `test_arrival_before_zero_is_clamped` | 1 / (0,) | `(-3, 0), (0, 0)` | `actual_arrival == (0, 5)`, `gate_in[0] == 0` |
| `test_turnaround_never_below_one_block` | 1 / (0,) | `(0, 0), (-10, 0)` | `pushback[0] == 1` |
| `test_overrun_past_horizon_has_zero_end_idle` | single flight (0, 8), 1 gate, horizon 10 | `(0,), (5,)` | `pushback == (13,)`, `objective == 0` |

- [ ] **Step 2: Run them**

Run: `uv run pytest tests/test_simulator.py -v`
Expected: all PASS if Task 2's loop follows the pseudocode. A failure points to a gap in the loop: fix `simulator.py` and re-run.

- [ ] **Step 3: Commit**

```bash
git add tests/test_simulator.py simulator.py
git commit -m "Test simulator under delays and gate buffers"
```

---

### Task 4: Apron: overfilled problems and plan validation

**Files:**
- Modify: `tests/test_simulator.py`
- Modify: `simulator.py` (validation at the start of `simulate`)

**Interfaces:**
- Consumes: Task 2.
- Produces: `simulate` raises `ValueError` matching `"no compatible gate"` for a flight no gate accepts, and `"plan"` for a plan that lists a flight twice or uses an unknown gate or flight. Unplanned flights are allowed: they go to the apron.

- [ ] **Step 1: Write the failing tests**

```python
def test_overfilled_flight_waits_on_apron():
    # 4 flights arrive 0..3, all depart 10, 3 gates, horizon 20
    plan = Solution({1: (1,), 2: (2,), 3: (3,)})          # flight 4 unplanned
    result = simulate(problem, plan)
    assert result.gate[3] == 1 and result.gate_in[3] == 10
    assert result.waits == (0, 0, 0, 7)
    assert result.pushback[3] == 17
    assert result.reassigned(plan) == (4,)
    assert result.objective(problem) == (0 + 0 + 9) + (1 + 100) + (4 + 100) + 7   # 221

def test_apron_queue_is_first_come_first_served():
    # arrivals (0, 1, 2), departures (10, 4, 5), 1 gate, plan {1: (1,)}
    assert result.gate_in == (0, 10, 13)
    assert result.waits == (0, 9, 11)

def test_flight_without_compatible_gate_is_rejected():
    problem = replace(AircraftGateProblem.homogeneous([0], [5], 1, 10), compatible=((False,),))
    with pytest.raises(ValueError, match="no compatible gate"):
        simulate(problem, Solution({1: ()}))

def test_plan_with_duplicate_flight_is_rejected():
    with pytest.raises(ValueError, match="plan"):
        simulate(paper_example(), Solution({1: (1, 5), 2: (1,), 3: ()}))
```

- [ ] **Step 2: Run them to verify the validation tests fail**

Run: `uv run pytest tests/test_simulator.py -v -k "not compatible"`
Expected: the overfilled and FIFO tests PASS (Task 2's loop already handles them); the duplicate-plan test FAILS. The no-compatible-gate test is excluded because it would loop forever until validation exists.

- [ ] **Step 3: Implement validation at the top of `simulate`**

Check, in order: integer times (from Task 2), realisation length, each flight has at least one compatible gate, plan gates in 1..M, plan flights in 1..N, no flight listed twice.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add simulator.py tests/test_simulator.py
git commit -m "Apron queue tests and plan validation in simulator"
```

---

### Task 5: Delay sampler

**Files:**
- Create: `sampler.py`
- Create: `tests/test_sampler.py`

**Interfaces:**
- Consumes: `Realisation` (Task 2).
- Produces:
```python
DELAY_SD_BLOCKS: float = 1 / NormalDist().inv_cdf(0.95)   # ≈ 0.608
MAX_DELAY_BLOCKS: int = 12
def sample_realisation(problem: AircraftGateProblem, seed: int | None = None,
                       sd: float = DELAY_SD_BLOCKS,
                       cap: int = MAX_DELAY_BLOCKS) -> Realisation: ...
```

- [ ] **Step 1: Write the failing tests**

```python
def test_sigma_puts_90_percent_within_one_block():
    d = NormalDist(0, DELAY_SD_BLOCKS)
    assert d.cdf(1) - d.cdf(-1) == pytest.approx(0.90, abs=1e-9)

def test_same_seed_same_realisation():
    assert sample_realisation(paper_example(), seed=1) == sample_realisation(paper_example(), seed=1)
    assert sample_realisation(paper_example(), seed=1) != sample_realisation(paper_example(), seed=2)

def test_delays_are_integers_within_cap():
    r = sample_realisation(many_flights, seed=0, sd=50)
    delays = r.arrival_delay + r.turnaround_delay
    assert all(isinstance(d, int) and -12 <= d <= 12 for d in delays)
    assert 12 in delays and -12 in delays

def test_delay_distribution_matches_sigma():
    # many_flights: 5000 flights, arrivals 0, departures 5, 1 gate, horizon 10
    delays = r.arrival_delay + r.turnaround_delay
    assert abs(mean(delays)) < 0.05
    expected_on_time = NormalDist(0, DELAY_SD_BLOCKS).cdf(0.5) * 2 - 1      # ≈ 0.59
    assert delays.count(0) / len(delays) == pytest.approx(expected_on_time, abs=0.03)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_sampler.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sampler'`

- [ ] **Step 3: Implement `sample_realisation`**

Use `random.Random(seed).gauss(0, sd)`, then `round`, then clip to [-cap, cap]. Draw all arrival delays first and all turnaround delays second, so adding a field later doesn't reshuffle existing draws.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add sampler.py tests/test_sampler.py
git commit -m "Add seeded delay sampler"
```
