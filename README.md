# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 paid
places).

## What it does

`main.py` (Python 3.13, standard library only, deterministic, no network)
reads one JSON snapshot of Roblox game records from `/input/<id>.in` (or from
the paths given on the command line, or stdin) and writes a ranked shortlist
of at most 10 game ids to `/output/<id>.out`.

Only games under 25,000 total visits are eligible. Each game is scored by two
models fitted offline on the kit's 12 public practice snapshots (2,325 games
with public breakouts and 30-day outcomes):

1. a ridge regression predicting log(30-day future visits) from the 14 daily
   counts, favorites share, session length and age, converted to a breakout
   probability against the visits still needed to reach 100,000;
2. a logistic regression predicting P(breakout) directly from the same
   features.

Games rank by the average of the two models' normalized ranks. A week where
nothing breaks out is recognised from the platform as a whole — flat total
daily visits (log-slope < 0.01 and last-3-days < 1.08× first-3-days) — and
answered with the empty list, the only answer that scores on such a week.

## Local grading (official kit checker)

```
python3 main.py <kit>/examples/input/<id>.in out/<id>.out
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/<id>.in <kit>/examples/reference/<id>.out out/<id>.out
```

Result on the 13 public examples (2026-12-06, fresh sealed build):
**7 of 13 pass** — ex1 1.0000, p07 0.4896, p08 0.8486, p09 0.5552, p10 1.0000,
p11 1.0000, p12 1.0000; near misses p04 0.3719, p03 0.3590, p06 0.3437,
p05 0.2337, p02 0.2489, p01 0.0948. Mean score 0.5804. Bar is 0.4 (ex1: 1.0).
Each case runs in well under the 2 s cap; repeated runs are byte-identical.

## Files

- `main.py` — the entry (fitted weights embedded as constants)
- `LICENSE` — MIT (written by `makefun init`)
