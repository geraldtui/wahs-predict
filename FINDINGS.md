# Warriors Match Prediction — Feature Engineering Findings

This document explains how `predict_warriors.py` evaluates itself, how it makes
its final prediction, and what happened when four candidate features were
each added one at a time (one per git branch, each stacked on the last).

> **Updated 2026-08-20** with results re-run against a refreshed dataset
> (776 completed matches, up from 768 — see `update_match_data.py`, which
> scraped rugbyleagueproject.org directly after the upstream repo's own
> scrape stalled at Round 16). All five branches were re-evaluated from
> scratch rather than just appending new numbers, because — as the new
> "Why do these numbers move around?" section below explains — even small
> dataset changes shift every fold's boundaries, not just the newest games.

## The pipeline in one paragraph

The script loads every New Zealand Warriors match from 1995 to today (776
completed games) from a local clone of the `uselessnrlstats` data repo,
labels each one `warriors_win = 1` (win) or `0` (loss/draw), builds a set of
numeric features for each match using only information that would have been
knowable *before kickoff*, and trains a Logistic Regression classifier on
that. Two separate things are then done with the trained model: it is
**evaluated** (to get an honest accuracy estimate) and it is **used to
predict** the next Warriors fixture that has no recorded score yet. These use
different techniques, explained below.

## What is a "fold"?

A **fold** is one round of "hold some data back, train on the rest, test on
what you held back." A single 80/20 split does this once; cross-validation
does it several times with a different slice held back each round, so the
accuracy estimate isn't just the result of one lucky or unlucky split.

Because match results are chronological, folds here can't be random — testing
a 2003 model on 1998 results would let the model implicitly "see the future."
Instead the script uses **walk-forward (expanding-window) cross-validation**:
each fold trains on everything up to a point in time and tests only on the
next block of games, always moving forward:

```
Fold 1: train on games 1-128   ->  test on games 129-256
Fold 2: train on games 1-256   ->  test on games 257-384
Fold 3: train on games 1-384   ->  test on games 385-512
Fold 4: train on games 1-512   ->  test on games 513-640
Fold 5: train on games 1-640   ->  test on games 641-768
```

Five folds means five independent accuracy checks. Averaging them gives a
more trustworthy number than one split, and the spread between folds (the
standard deviation) tells you how stable that number is — a tight spread
means the result isn't a fluke of *which* games ended up in the test set.

## How the final prediction is actually made

The walk-forward folds above exist purely to measure accuracy — none of
those fold-specific models are used to predict anything. For the actual
"what will happen in the next game" answer, the script does something
different:

1. It finds the earliest Warriors fixture in the dataset with no recorded
   score yet (currently: Round 25, 2026-08-22, away vs South Sydney
   Rabbitohs — Round 16 and every round through 24 now have real results
   after the data refresh).
2. It builds that fixture's feature values (opponent, rolling form, etc.)
   from data available strictly before that date.
3. Because a single Logistic Regression fit is deterministic (the same
   inputs always give the same answer), it **bootstrap-resamples** the 768
   completed matches with replacement 100 times, refitting a fresh model on
   each resample, and predicts the fixture's win probability each time.
4. The 100 probabilities are averaged, and the spread between them (std
   dev) shows how sensitive the prediction is to exactly which historical
   matches the model happened to be trained on.

This is why "average predicted win probability" is meaningful rather than
just repeating one deterministic number 100 times.

## Baseline: how good is "good"?

Before judging any accuracy number, it's worth knowing what a trivial,
no-data-science answer would score. The Warriors have won 356 of 776
completed matches (45.9%) — so a model that *always* predicts "loss or draw"
scores **54.1%** accuracy for free, no features required. Every accuracy
number below should be read relative to that 54.1% floor, not to 50%.

## Feature-by-feature results

Branches, each stacked on the previous one:

```
main (4 baseline features: is_home, opponent_id_encoded,
      rolling_avg_points_scored, rolling_avg_points_conceded)
 └─ feature/opponent-recent-form
     └─ feature/head-to-head-record
         └─ feature/ladder-position
             └─ feature/rest-days
```

| Branch | Feature added | Walk-forward CV accuracy | Std dev | Change vs. parent branch |
|---|---|---|---|---|
| `main` | *(baseline)* | 0.5907 | 0.0124 | — |
| `feature/opponent-recent-form` | Opponent's own rolling win rate (last 5 games, league-wide) | 0.6047 | 0.0163 | +1.4 pts |
| `feature/head-to-head-record` | Warriors' all-time win rate vs this specific opponent | **0.6109** | 0.0192 | **+0.6 pts** |
| `feature/ladder-position` | Warriors' own normalized ladder standing | 0.6047 | 0.0130 | −0.6 pts |
| `feature/rest-days` | Days since the Warriors' previous match | 0.5969 | 0.0139 | −0.8 pts |

Per-fold detail (fold boundaries themselves shifted from the data refresh —
see below):

| Fold | main | +opponent-form | +head-to-head | +ladder | +rest-days |
|---|---|---|---|---|---|
| 1 | 0.6047 | 0.5891 | 0.5891 | 0.5969 | 0.5736 |
| 2 | 0.5891 | 0.5969 | 0.6124 | 0.5891 | 0.6047 |
| 3 | 0.6047 | 0.6202 | 0.6357 | 0.6047 | 0.6124 |
| 4 | 0.5736 | 0.6279 | 0.6279 | 0.6279 | 0.6047 |
| 5 | 0.5814 | 0.5891 | 0.5891 | 0.6047 | 0.5891 |

The upcoming fixture prediction also moved to a new match (Round 25, away
vs South Sydney Rabbitohs) with the data refresh — every branch now leans
toward a loss, but by varying margins: 0.417 (baseline) -> 0.455 (opponent
form) -> 0.454 (head-to-head) -> 0.445 (ladder) -> 0.444 (rest days).

### The headline change: head-to-head record's ranking flipped

In the original write-up, head-to-head record was the *second-worst*
feature (−0.3 pts vs. its parent branch). With 8 more real games added, it's
now the *best*-performing branch of all five (0.6109, +0.6 pts vs. its
parent, and higher than opponent-recent-form's own 0.6047). Nothing about
the feature's code changed — only the data did. That reversal is the most
important finding in this update, and the "why do these numbers move
around" section below is dedicated to explaining it, because at this sample
size a ranking flip like this is a real risk, not a bug.

### 1. Opponent's recent form

**+1.4 points** now, down from +2.8 in the original run, but still a clear
net positive and still the most defensible fix of the four: it replaces a
meaningless integer ID with an actual opponent-strength signal. Its std dev
also grew a lot (0.0115 -> 0.0163), which is worth noting alongside the
accuracy drop — see the variance discussion below.

### 2. Head-to-head record — now the strongest feature

**+0.6 points**, a full reversal from the original −0.3. This is the
clearest illustration in this whole exercise of a feature whose true value
was never well-determined by 768 games — expanding head-to-head win rates
are built from very few observations per opponent (most match-ups have only
30-60 meetings across 31 years), so the feature's *effective* signal is
disproportionately sensitive to whichever handful of games happen to fall
on either side of a fold boundary. It also carries the highest std dev of
any branch, both before (0.0161) and after (0.0192) — high variance was
the warning sign all along that this feature's ranking wasn't settled.

### 3. Warriors' own ladder position

**−0.6 points** now, versus −1.1 before — still negative, but less so, and
this branch now also ties opponent-recent-form's raw accuracy (0.6047),
just via a worse marginal contribution once head-to-head is already in the
model. The redundancy explanation from the original write-up still holds:
ladder position correlates heavily with the existing
`rolling_avg_points_scored`/`conceded` features. Its std dev, notably, is
the *lowest* of the four candidate features in both runs (0.0131 -> 0.0130)
— essentially unchanged despite the accuracy shift, which fits a feature
that adds little marginal information rather than adding noisy information.

### 4. Days since last game (rest)

**−0.8 points**, consistent with the original −0.6 — the one feature whose
direction (negative but small) held steady across the data refresh. NRL
scheduling is uniform enough (typically a 6-7 day turnaround) that this
input has low inherent variance, which likely explains why its ranking
didn't move much even though every fold's composition changed underneath
it.

## Why do these numbers move around so much from adding 8 games?

Adding roughly 1% more data (768 -> 776 rows) shifted every branch's
accuracy by 0.2-1.1 points, and flipped a feature's rank from worst to
best. That's disproportionate to the size of the change, and it's worth
understanding why rather than just reporting it.

**1. `TimeSeriesSplit` fold boundaries are position-based, not date-based.**
It divides however many rows exist into `n_splits + 1` equal-sized chunks.
Adding 8 rows at the end doesn't just extend the last fold — it shifts
*every* fold's train/test boundary by a few rows (e.g. fold 1's training set
grew from 128 to 131 games). That means fold 1's test set is now a
partly-different set of early-2000s games than before, even though nothing
about the 2000s data itself changed. Every one of the "per-fold" numbers
above is measuring a slightly different slice than the original write-up
did — this alone explains most of the movement, including in the `main`
baseline (0.5875 -> 0.5907), where no feature code changed at all.

**2. Small test folds have real sampling noise.** Each fold tests ~129
games. For a classifier operating in the ballpark of 55-60% accuracy, the
expected sampling noise on a single fold is roughly ±4-5 percentage points
just from which specific games land in that slice (standard error on a
binomial proportion at n≈129 is about `sqrt(0.5*0.5/129) ≈ 0.044`). A 0.6-
to 1.4-point difference between two branches is well inside that noise
band. The *stacked, repeated* pattern across 5 folds and 2 independent data
snapshots is what makes a result trustworthy — a single branch's number in
isolation is not.

**3. Features built from small per-category samples are structurally more
volatile than features built from large pools.** This is the concrete
mechanism behind the head-to-head flip. `opponent_recent_win_rate` draws
from ~30 league-wide games per estimate (5-game rolling window across 35
teams' full histories) — a broad, stable pool. `head_to_head_win_rate`
draws from an expanding mean over just that one opponent's past meetings —
often single digits early in the dataset. A feature estimated from a small
sample has high variance in what it actually represents from row to row,
so it is inherently more sensitive to exactly which rows a random-ish fold
boundary happens to include or exclude. The std dev columns above are a
direct readout of this: head-to-head's std dev (0.0161 -> 0.0192) is the
highest of the four candidates in both runs, while the low-variance,
large-pool ladder-position feature's std dev barely moved (0.0131 ->
0.0130) despite everything else shifting around it.

**4. Redundant features are noisier to rank, not just less useful.** Both
ladder-position and head-to-head overlap substantially with other features
already in the model (recent scoring form, opponent strength respectively).
When two features carry similar information, whichever one "gets credit"
for that shared signal in a given fold can flip based on small data
changes — the model doesn't have a strong reason to prefer one over the
other, so noise decides. This is a second, independent reason (on top of
sample-size variance) that redundant features are the ones whose rankings
moved the most.

## Takeaways

- **The head-to-head ranking flip is the headline result of this update**:
  a feature judged "not worth it" on 768 games looked like the best one on
  776. That's not a contradiction in the methodology — it's the expected
  behavior of a feature built on small per-category samples, and it's a
  concrete argument for not trusting single-run comparisons at this sample
  size (~700-800 total matches, ~130 per fold).
- **Opponent's recent form remains the most defensible single addition** —
  it replaced a meaningless categorical ID with a real strength signal, and
  stayed net-positive across both data snapshots even as its exact margin
  moved.
- **Ladder-position and rest-days behaved consistently** across the update
  (both mildly negative, both times) — these are the two findings from the
  original write-up that held up, likely because their explanations
  (redundancy with existing features; genuinely low variance in the raw
  input) don't depend on small-sample noise the way head-to-head's does.
- Even at its best (0.6109), the model is only ~7 points above the 54.1%
  do-nothing baseline. Given how much movement 8 extra games produced,
  don't over-read any single accuracy figure in this document to more than
  one decimal place of confidence — the *direction* and *consistency* of a
  feature's effect across runs is more informative than its exact value.
