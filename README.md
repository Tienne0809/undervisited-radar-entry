# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tienne0809/undervisited-radar-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tienne0809/undervisited-radar-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): read one snapshot of Roblox game records and rank the games under 25,000 visits most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (pure stdlib, deterministic, ~0.06 s per snapshot) scores every
eligible game with two models fitted on the kit's 12 public practice
snapshots, then ranks by the sum of the two rank positions:

- a **logistic model** on 15 features: log-linear growth slope over the
  14 days, recent level (last 3 / last 7 days), a one-day-spike penalty,
  favorites share, session length, age, and the visits still needed;
- a **ridge model** predicting log(actual 30-day visits / visits needed).

Spikes are penalised (they fade within days); sustained growth, high
favorites share and long sessions are rewarded.

The **week kind** is read off the established games' median 7-day drift,
which separates the four kinds cleanly in the practice data. It sets the
list length, because extra picks past the number of breakouts dilute the
DCG divisor: no-breakout week → empty list, quiet → 3 picks, normal → 4,
viral → 10.

## Revision (2026-12-04)

Three measured changes, each verified against all 13 public examples
with the kit checker (no example scores lower than before):

- **Slope reliability shrinkage (ridge model).** The ridge model now
  reads the growth slope multiplied by nz/(nz+1), where nz is the number
  of days actually observed. A slope fitted on 3–4 launch days is mostly
  launch-ramp noise and let those games outrank sustained growers; the
  shrinkage lifts the marginal breakouts of quiet/normal weeks into the
  list (p04: 0.34 → 0.49). The ridge log-need weight is also zeroed —
  refitting checks showed it only hurt.
- **Quiet-week log-need flip (logistic model).** In quiet weeks the
  logistic weight on log(visits still needed) flips from +0.30 to −0.6:
  when the whole market drifts down, the games that still cross 100k
  are the ones already closest to it. In normal/viral weeks low-visit
  rockets dominate and the original weight stands (p01: 0.23 → 0.47).
- **Confidence-gap cutoff.** In quiet/normal weeks the list stops early
  when the combined rank sum jumps by 8 or more between consecutive
  picks — the models have run out of plausible candidates and extra
  picks only dilute the divisor (p02: 0.59 → 0.77).

## Practice scores (kit checker, bar 0.4)

| case | score | case | score | case | score |
|------|-------|------|-------|------|-------|
| ex1  | 1.00  | p05  | 0.44  | p09  | 0.54  |
| p01  | 0.47  | p06  | 0.59  | p10  | 1.00  |
| p02  | 0.77  | p07  | 0.64  | p11  | 1.00  |
| p03  | 0.77  | p08  | 0.86  | p12  | 1.00  |
| p04  | 0.49  |      |       |      |       |

13/13 pass (total 9.55 vs 8.86 before the revision). Leave-one-snapshot-out
for the original weights (honest estimate, weights refit without the
tested week): 8/9 breakout weeks ≥ 0.4 and all 3 no-breakout weeks
answered with an empty list. The remaining headroom is the flat-then-rising
games that no snapshot signal separates from near-misses.
