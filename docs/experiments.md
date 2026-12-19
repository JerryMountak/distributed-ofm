# Experiments

Five experiments, each a set of arms in `configs/experiments.json`. An arm is
a set of overrides of the base config `configs/dofm.json`; arms shared by
several experiments run once.

| experiment | question | arms |
|---|---|---|
| `exp1_incident` | How do the mechanisms work together in one incident? | one run with a fault and a capacity drop (timeline figure) |
| `exp2_capacity` | Do compact items and the controller keep diagnosis timely as the uplink shrinks? | framework, fixed level, fixed full precision (256, 32); each at ample, moderate, limited capacity |
| `exp3_alarms` | Do local alarms shorten the delay compared with routine rounds alone? | alarms on / ignored, at Tr = 60, 120, 240 s |
| `exp4_selection` | Does cloud feedback direct which services an escalation requests? | suspects guided by each diagnosis (widened by rank) / fixed at entry |
| `exp5_overall` | What does the whole framework give over sending everything every round? | framework / routine rounds only at (256, 32) with no local check or escalation; ample and limited; plus live-item runs for edge time |

## Data and protocol

- **Cases.** One run = one fault injection with a clean healthy lead-in of at
  least one window (60 s) since the previous fault. Only TrainTicket has such
  cases (SocialNetwork faults are 33-43 s apart): train 40, validation 24
  (episodes 11, 13, 14, 17), test 8 (episode 8: 2 cpu_load, 3 network delay,
  3 network loss). Grouped cross-validation was considered and not used: the
  design choices were made on train and validation episodes.
- **Offsets.** Each case runs at 4 fault offsets within Tr (fewer for short
  Tr, [deployment.md](deployment.md)); the same offsets in every arm. Live
  arms run offset 0 only.
- **Paired runs.** Same cases, models, capacity profile, fault timing and
  seed in every arm. Compared variants are config flags on one code path.
- **Measure.** Delay from t_f to the first correct diagnosis
  ([architecture.md](architecture.md)); a run lasts until 300 s after t_f.
  Reported: success rate next to median delay of the successful cases, bytes
  and encoder runs split into routine and escalation, edge processing time.
- **Settings** are chosen on validation and frozen (`"frozen": true`) before
  any test run; the runner refuses test runs until then. Test is reported per
  case beside validation, which is labelled as the set the settings were
  chosen on.

## Settings

- **Capacity** (from the size of one full round and the 30 s round deadline):
  ample 30 kB/s (a full-precision round, 83.5 kB, drains in 10% of the
  deadline); moderate 1 kB/s ((32, 32) fits, full precision does not);
  limited 20 B/s (not even the cheapest full round, 1.0 kB, fits: rounds are
  partial, metrics first).
- **Level cap, fixed levels, uncertain threshold**: [models.md](models.md).
- **Exp 5 baseline interval**: routine rounds only at full precision, Tr in
  {15, 30, 60} s on validation (`settings` experiment, 168 runs):
  Tr 15 s 83% correct, median 24.9 s; 30 s 77%, 40.2 s; 60 s 66%, 70.2 s. The
  lowest median delay among intervals whose rounds meet the deadline:
  **Tr = 15 s**. At 20 B/s no interval meets it (a full-precision round takes
  70 min); the same Tr is used and reported as such.
- **Exp 1 case**, fixed before its run: the first cpu_load test injection
  (episode 8, injection 3, ts-notification-service), offset 0, because
  cpu_load is the only fault type that raises a local alarm, so all three
  mechanisms appear. Capacity drops from 30 kB/s to 20 B/s at t_c = 95 s
  after the run start, after the first round (90 s) and before
  t_f = 101.8 s, until the end. The cloud sizes shares from the configured
  profile, so it knows the drop schedule.

## Running

Run from the repository root on the cloud host, inside `tmux`: a full
experiment takes hours. The source must be committed (every run records the
commit, and the edge host builds `dofm:<commit>` once).

```bash
python -m scripts.run_experiment status [exp2_capacity ...]          # done/planned runs per arm
python -m scripts.run_experiment run exp2_capacity --split validation [--parallel 8]
python -m scripts.run_experiment report exp2_capacity --split validation
```

`run` is resumable: runs with a `summary.json` are kept, anything else is run
again from scratch; stop with Ctrl-C and repeat the command. A failed run
prints `FAILED (...), see <run dir>.out` (the run's output and the last lines
of each container log). Runs are stored per arm:
`runs/arms/<arm>/<split>/e<episode>_i<injection>_o<offset>`. Changing an
arm's settings after it has runs is refused; comments may change.
`--dry-run N` uses the first N cases at offset 0 under `runs/dryrun`.

`report` prints a table per arm and writes
`results/experiments/<experiment>_<split>.json` (every run with its faults,
delays, bytes, encoder runs and edge time). One run in detail:
`python -m distributed_ofm.runtime.summary <run dir>`; its timeline:
`python -m scripts.plot_incident <run dir>`. After a successful run its
inputs (~40 MB) are deleted; logs and summaries (~1 MB) stay.

## Sanity checks

Checked on every batch before reading results:

- bytes and encoder runs recomputed from the logs equal each edge's counters
  (all runs);
- no late routine reply at ample capacity;
- each switch does what it says (fixed arms send only their level;
  alarms-ignored arms have no alarm-started escalation; fixed suspects never
  widen; routine-only arms have no local check or escalation);
- healthy time: escalations start only from round verdicts, 8.4 per hour on
  validation at Tr = 60 s (healthy time in case runs is the recovery right
  after the previous fault).

## Run record

- **2026-12-07/08.** Validation dry run of all arms (3 cases, offset 0): all
  checks pass; no setting changed afterwards. `settings` runs (168) choose
  the Exp 5 baseline interval; config frozen.
- **2026-12-09.** The cloud now diagnoses each escalation request once, after
  all its replies or at its deadline (before: every reply). Validation runs
  of escalating arms made before the change were deleted and rerun.
- **2026-12-09/16.** Exp 5 (validation 240 runs, test 80 + 32 live), Exp 3
  (480 + 160), Exp 2 (672 + 224), Exp 4 (96 + 32).
- **Re-run after the quiet exit (2026-12-14/16).** Reading the Exp 2 and
  Exp 4 results, test included, showed escalations that never ended: entered
  on an uncertain round verdict, followed only by non-anomalous diagnoses, so
  no exit applied before the 600 s cap, and routine rounds stayed paused for
  the rest of the run (10-45% of runs per escalating arm; 18 of 22 failed
  validation cases of the framework). The fix adds the quiet exit (3
  consecutive non-anomalous diagnoses), reusing the stable exit's count, so
  no new value was tuned. Because the fix came after seeing test results,
  every arm that escalates was re-run, validation first, then test
  (validation 1,344 runs, test 464 including 16 live), on image
  `dofm:4f1d5b5`. The earlier results are kept locally, untracked
  (`runs/archive_pre_6s/`), and are not reported. Not re-run: routine-only arms (never escalate) and fixed
  full precision at 20 B/s (no reply ever arrives, so it never escalates).
  After the fix, no framework run ends inside an escalation open for more
  than 120 s.
- **2026-12-16.** Exp 1, one run: counters match, no late reply. The
  escalation began from the first round's verdict (window ending at 90 s,
  before t_f) on another service; the faulty service's alarm 0.9 s later
  widened it. Correct diagnosis 27 s after t_f, stable exit at 156 s; rounds
  after the drop are partial (45 of 81 items, metrics first).

Images of the reported runs: `dofm:4f1d5b5` for every arm that escalates
and Exp 1; `dofm:efca702` for the routine-only arms; `dofm:3b59488` for fixed
full precision at 20 B/s. The source differs between them only in the escalation
rules and the Exp 4 switch, which these arms never reach, and all have the same package set
(`deploy/constraints.txt`).

## Known effects to report

- **Late replies at 20 B/s.** The controller fills each node's share, so the
  three routine replies fill the link up to the deadline. With live encoding
  (0.3-1 s) the last node's reply misses the deadline by 0.2-1.2 s. With
  replayed items the same happens when an alarm or escalation starts while a
  round is draining, because escalation replies go first (validation: 6
  routine and 8 escalation replies late by 0.6-3.4 s; test: 1 and 1). The
  controller budgets bytes, not edge processing time.
- **Overloaded links never settle.** Where diagnoses stop because replies do
  not arrive (fixed full precision at 1 kB/s, fixed level at 20 B/s), some
  escalations stay open until the run ends.
