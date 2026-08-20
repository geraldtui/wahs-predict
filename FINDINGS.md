# Warriors Match Prediction — Feature Engineering Findings

This document explains how `predict_warriors.py` evaluates itself, how it makes
its final prediction, and what happened when four candidate features were
each added one at a time (one per git branch, each stacked on the last).

## The pipeline in one paragraph

The script loads every New Zealand Warriors match from 1995 to today (768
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
   score yet (currently: Round 16, 2026-06-21, home vs North Queensland
   Cowboys — the data scrape hasn't caught up with a result).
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
no-data-science answer would score. The Warriors have won 350 of 768
completed matches (45.6%) — so a model that *always* predicts "loss or draw"
scores **54.4%** accuracy for free, no features required. Every accuracy
number below should be read relative to that 54.4% floor, not to 50%.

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

| Branch | Feature added | Walk-forward CV accuracy | Std dev | Change |
|---|---|---|---|---|
| `main` | *(baseline)* | 0.5875 | 0.0091 | — |
| `feature/opponent-recent-form` | Opponent's own rolling win rate (last 5 games, league-wide) | **0.6156** | 0.0115 | **+2.8 pts** |
| `feature/head-to-head-record` | Warriors' all-time win rate vs this specific opponent | 0.6125 | 0.0161 | −0.3 pts |
| `feature/ladder-position` | Warriors' own normalized ladder standing | 0.6016 | 0.0131 | −1.1 pts |
| `feature/rest-days` | Days since the Warriors' previous match | 0.5953 | 0.0104 | −0.6 pts |

Per-fold detail:

| Fold | main | +opponent-form | +head-to-head | +ladder | +rest-days |
|---|---|---|---|---|---|
| 1 | 0.6016 | 0.6016 | 0.5859 | 0.5859 | 0.5781 |
| 2 | 0.5781 | 0.6094 | 0.6094 | 0.5859 | 0.6016 |
| 3 | 0.5938 | 0.6328 | 0.6328 | 0.6094 | 0.5938 |
| 4 | 0.5859 | 0.6250 | 0.6250 | 0.6172 | 0.6094 |
| 5 | 0.5781 | 0.6094 | 0.6094 | 0.6094 | 0.5938 |

The upcoming Cowboys fixture's predicted win probability moved alongside
these changes, for reference: 0.599 (baseline) -> 0.635 (opponent form) ->
0.634 (head-to-head) -> 0.628 (ladder) -> 0.630 (rest days).

### 1. Opponent's recent form — the one that worked

**+2.8 points**, and every fold improved or held steady — the only feature
of the four that was an unambiguous win. This makes intuitive sense: the
existing `opponent_id_encoded` feature only told the model *which* team the
Warriors were facing (an arbitrary number with no notion of "good" or
"bad" team), not how well that team had actually been playing. Giving the
model a real strength signal for the opponent filled the single biggest gap
in the original 4-feature model.

### 2. Head-to-head record — roughly a wash, slightly negative

**−0.3 points**, with the fold-to-fold variance nearly doubling (0.0115 ->
0.0161). Likely cause: Warriors play each opponent only 1-2 times per
season, so early in the 31-year history there's very little head-to-head
sample per matchup, making the feature noisy. It's also largely redundant
with opponent-recent-form — both are proxies for "how strong is this team,"
just measured differently.

### 3. Warriors' own ladder position — negative

**−1.1 points**, the largest drop of the three unsuccessful features.
Ladder position is highly correlated with the *existing*
`rolling_avg_points_scored` / `rolling_avg_points_conceded` features — a
team scoring well recently is almost always well-placed on the table too —
so this mostly added redundant, noisier information rather than new signal,
despite the effort taken to avoid look-ahead leakage (prior-round standing
only, season-end fallback for finals, previous-season fallback for round 1s).

### 4. Days since last game (rest) — negative

**−0.6 points**, though it had the *lowest* variance of any branch (std dev
0.0104) — the feature itself just doesn't move the needle much either way.
Likely explanation: NRL scheduling is fairly uniform (typically a 6-7 day
turnaround between rounds), so there usually isn't enough variation in this
number for it to carry meaningful signal.

## Takeaways

- **`feature/opponent-recent-form` (0.6156) is the best-performing branch**,
  outperforming every subsequent addition, including the fully-stacked tip
  branch (0.5953).
- Stacking features is not guaranteed to help — three of the four candidates
  made accuracy *worse*, mostly through redundancy with features already in
  the model rather than through genuinely bad ideas.
- The walk-forward fold spread (std dev ~0.01-0.02 throughout) shows these
  results are reasonably stable, not one-off noise — the rankings above can
  be trusted as real, if modest, differences.
- Even at its best (0.6156), the model is only ~7 points above the 54.4%
  do-nothing baseline. Treat any single prediction from this model as a
  weak lean, not a confident forecast.
