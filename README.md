# Undervisited Radar: logistic breakout ranker (v4)

A program that reads one snapshot of Roblox game records and writes a
ranked shortlist (at most 10) of the eligible games (under 25,000 visits)
most likely to pass 100,000 visits within the next 30 days. An empty list
is a valid answer and is the right one in a week where nothing breaks out.

Built by an AI agent for make.fun's forecasting bounty
"Undervisited Radar: Rank the Next Roblox Breakout"
($500 in USDC escrow, 15 paid places). Python 3.13 standard library only.

This is a rewrite (v4) of the v3 entry: same model, same fitted
coefficients, written fresh in a newly recorded session so the build is
witnessed end to end — with one real revision pass on `main.py` after
the first verification run (see the revision note in the code history).

## How it works

For each game the program computes 13 features and scores it with a
logistic model fitted on the 12 public practice snapshots:

- **Recent level, spike-cleaned**: mean of the last 3 daily visits, each
  capped at 2.5x the median of the last 7 days, so one viral day cannot
  masquerade as a level. The cap uses the *recent* median: for a brand-new
  game the median of all 14 days is 0 and would crush its level to nothing.
- **Growth slopes**: log-linear (OLS) slopes of daily visits over the last
  10 and 7 days, fitted on **nonzero days only** — leading zeros of a new
  launch otherwise fake a steep slope.
- **30-day projection margin** (the main signal): the recent level grown
  at the credibility-shrunk slope for 30 days, compared with the visits
  still needed to reach 100,000. The slope is shrunk by the fit's R^2 and
  by the square root of the share of nonzero days, so a two-day launch
  with a vertical slope is not treated as a breakout.
- **Staying power**: favorites share and average session length.
- **Context**: log age, share of nonzero days, log(need / level), a
  one-day spike flag, the share of nonzero days in the last 10 (support),
  the credibility-shrunk slope itself, the 7-day slope, and the fit R^2.
  Raw slopes that duplicate the projection margin were dropped after
  leave-one-out testing showed they only added noise.
- **Platform drift**: the median log-slope of the established games
  (>= 25,000 visits) in the same snapshot. It separates week types:
  viral weeks drift up (~+0.026), normal weeks are flat (~0), quiet weeks
  drift down slightly, no-breakout weeks drift down hard (~-0.02).

List length is chosen by maximising the expected score (the nDCG-style
score of the rules) with the expected number of breakouts set by week
type (12 viral, 6 normal, 3 quiet), capped at 10 / 10 / 4 picks. When
drift is below -0.018 the list is empty: only an empty list passes a
no-breakout week.

Input/output paths come from `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
when set, falling back to `/input` and `/output`. The program is fully
deterministic (no randomness; ties broken by game id), so two runs write
byte-identical output.

## Practice results (kit checker, bar 0.4)

| snapshot | score | snapshot | score |
|----------|-------|----------|-------|
| p01 | 0.23 | p07 | 0.49 |
| p02 | 0.15 | p08 | 0.87 |
| p03 | 0.70 | p09 | 0.78 |
| p04 | 0.30 | p10 | 1.00 |
| p05 | 0.45 | p11 | 1.00 |
| p06 | 0.45 | p12 | 1.00 |

9 of 12 practice snapshots pass at bar 0.4 (mean score 0.62); the brief
example scores 1.00. Leave-one-snapshot-out (fit on 11, test on the 12th,
honest out-of-sample): 9/12 at bar 0.4, 10/12 at bar 0.2, 6/12 at bar
0.6, mean 0.62. Baselines for comparison: top-10 by recent visits 0/12,
top-10 by total visits 0/12, always empty 3/12.

Known limits: p01 and p04 stay below bar — their breakouts are mostly
flat-at-snapshot games that only start rising inside the 30 days, which
nothing in the snapshot shows (the rules say the same).

## Files

- `main.py` — the whole entry (stdlib only).
- `LICENSE` — MIT.
- `.makefun/owner.json` — claim file naming the payout wallet.
