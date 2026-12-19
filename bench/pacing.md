# Pacing the live benchmark

## Limits

| Limit | Value | What it means here |
|---|---|---|
| Calls per rolling 24 h | 90 (our ledger) | the binding limit |
| Tokens per minute | 8,000; a picture call takes 2,760, a text call 650 | one picture call every 21 s; plan 25 s |
| Tokens per day | 200,000 | not reached if reported usage (about 1,430 a picture call) is what counts; if the server counts 2,760, about 72 picture calls fill it. Not measured. |

## Calls per run

Measured only for our agent, on the desktop: one call for a single-action task, two for the scroll that was done
twice. Not measured for B0 and B1 on the live model. The plan assumes 1.25 calls for a single-action run and
about 2 for the other tasks.

## Plan for one evening (2026-12-19, fixed before any live run)

`python -m bench.matrix OUT --tonight --live` does part A and then part B, with the systems interleaved, and stops
cleanly when the 90 calls are used up or the charger is out. The same command takes it up again, on the same commit.

| Part | Runs | Gives |
|---|---|---|
| A | the 4 single-action tasks x 3 recorded takes x ours, B0, B1 = 36 | the headline: n = 12 per system |
| B | moved, covered, cancelled x 2 takes x ours, B1 = 12 | success, wrong and extra actions as counts |

About 55 calls for the 48 runs. The parts are reported apart and never pooled. All other tasks and systems, and
early start on against off, run on recorded answers and timings and are labelled as replayed. With n = 12 the
intervals are wide: success rates are about +-25 points, and there is no p95 claim.

## Plan over several days (replaced by the above)

| Day | Runs | Calls (expected) | Gives |
|---|---|---|---|
| 1 | the 4 single-action tasks x 5 recorded takes x ours, B0, B1 = 60 | about 75, 15 spare for discards | the headline: n = 20 per system |
| 2 and 3 | the other 8 tasks x 3 systems x 3 takes = 72 | about 135 in total | success, wrong and extra actions as counts |

Days are 24 h apart, counted from the last live call, desktop checks included: a smoke test takes up to 6 calls
out of the same 90. About 25 s per picture call makes day 1 roughly 30 minutes of hands off the desktop.
Every live answer is recorded, so the replayed ablations cost no calls.

## Which numbers suffer

- **p95:** with n = 20 it is the second largest value. Report p50 with its interval; make no p95 claim.
- **Success rates:** n = 20 gives an interval of about +-20 points. Small differences cannot be shown.
- **Other tasks:** 3 runs per task and system. Counts, not rates.
- **B0 on tasks of several steps:** it sends a picture every step. A third picture call within about 2 s of the
  others, and a fourth within a few seconds, is refused. Such a run is discarded and repeated, and may never
  complete. Report it as not measurable live under this limit, with the discard count, and give the replayed
  result beside it, labelled as replayed. The limit is not spread inside a run: that would slow B0 on purpose.
- **Discards** fall more on systems that make more calls, so the report must list them per system.

## What would have been cut, in this order

1. The third take of the other tasks (then 48 runs, about 90 calls, one day).
2. B0 on the tasks of several steps, live.
3. The other tasks live altogether: day 1 live, everything else on replayed model timing.

Not cut: the interleaved order, all three systems in the headline, the five takes.

## Before day 1

All done on 2026-12-19, with stand-in answers: `python -m bench.matrix` waits, records and hears the clips; ten voice
rehearsals of the smoke test passed in a row; one matrix of all 12 tasks, one take each, finished 36 of 36 runs with no
attempt discarded.
