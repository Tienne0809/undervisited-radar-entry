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

## Practice scores (kit checker, bar 0.4)

| case | score | case | score | case | score |
|------|-------|------|-------|------|-------|
| ex1  | 1.00  | p05  | 0.44  | p09  | 0.49  |
| p01  | 0.23  | p06  | 0.57  | p10  | 1.00  |
| p02  | 0.59  | p07  | 0.64  | p11  | 1.00  |
| p03  | 0.70  | p08  | 0.86  | p12  | 1.00  |
| p04  | 0.34  |      |       |      |       |

11/13 pass. Leave-one-snapshot-out (honest estimate, weights refit without
the tested week): 8/9 breakout weeks ≥ 0.4 and all 3 no-breakout weeks
answered with an empty list. The two misses (p01, p04) are quiet weeks
whose breakouts are mostly marginal or flat-then-rising games that no
snapshot signal separates from near-misses.
