# Single-qubit performance benchmarks

Answer "how fast is this?" with reproducible numbers rather than anecdote.
Scope is deliberately **single-qubit**: multi-qubit scaling is superlinear
(5 transmons at dim 243 take ~7 s, 6 take ~111 s) and is covered in
`ROADMAP.md` rather than here.

```sh
cd demo/suqu-experiment
python3 benchmark/run_benchmarks.py            # full run, medians over 3
python3 benchmark/run_benchmarks.py --quick    # 1 repeat, 10 s per bench
python3 benchmark/run_benchmarks.py --list     # what exists, and its budget
python3 benchmark/run_benchmarks.py --only 06 --repeats 5
```

Every run writes a new directory so history is kept:

```
benchmark/results/2025-11-25T13-35-14Z/
  report.md      # tables + "reading these numbers"
  results.json   # same data, for plotting / regression tracking
```

## What each bench measures

| Bench | Knob | What to look for |
|---|---|---|
| `01_experiment_types` | which experiment | relative cost of the five experiments |
| `02_sweep_cases` | number of sweep points | should be linear (~10 ms/case) |
| `03_resolution` | output time points (`dt`) | linear; the engine takes 200 RK4 substeps per interval |
| `04_levels` | Hilbert size (2…16 levels) | weak growth at single-qubit scale |
| `05_closed_vs_open` | ket vs density matrix | open system costs ~7x (rank-2 to rank-3 object) |
| `06_frame` | rotating vs lab frame | rotating is ~20x faster for the same physics |
| `07_shot_averaging` | quasi-static shots | ~56 ms/shot, one engine call per shot |
| `08_notebooks` | the deliverable notebooks | end-to-end cost of what a user actually runs |

## Reading the numbers

- **`wall`** is what the user waits for, and **includes ~1.5 ms of process
  startup** per engine call (the demo shells out to `suqu_engine`).
- **`engine`** is the solver's own reported time, so `wall - engine` is the
  Python/JSON/subprocess overhead.
- **`per case`** divides by the number of sweep points: a whole sweep is one
  engine call, which is the demo's main performance story.
- **`per 1000 output points`** is only shown when a bench declares a uniform
  time grid; otherwise it would be a meaningless average (T1's grid length
  depends on its delay).
- **medians** come from `--repeats`; a single repeat makes `±` read `0.00`,
  which means "unknown", not "perfectly stable".

## Caveats

- Single-qubit only — says nothing about the multi-qubit cost that real
  circuits care about.
- **No QuTiP baseline** exists in this project, so this answers "how fast is
  Suqu", not "how fast compared to QuTiP".
- Numbers are machine-specific. Each report records `nproc`, platform, and the
  engine's SHA-256 prefix so two reports are comparable.
- The notebooks bench runs the real notebooks; it is the slowest bench and is
  clamped by its budget.
