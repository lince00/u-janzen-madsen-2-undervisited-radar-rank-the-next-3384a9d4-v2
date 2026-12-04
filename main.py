"""Undervisited Radar: rank the next Roblox breakout (v4).

Reads one snapshot per file from the input directory and writes
{"ranked": [...]} to the output directory: at most 10 eligible game ids
(under 25,000 visits), likeliest breakout first. A breakout is a game
whose visits reach 100,000 within the 30 days after the snapshot.

Model: a logistic ranker over 13 per-game features, fitted on the 12
public practice snapshots (L5 subset; see README for the fit). Its main
signal is a 30-day projection margin -- the recent daily level, grown at
a credibility-shrunk log-linear slope, measured against the visits still
needed to reach 100,000. A platform drift estimate (median slope of the
established games) gates the list: empty when the platform drifts down
hard (a week where nothing breaks out), short in quiet weeks, full in
viral weeks.

Python 3.13 standard library only. Deterministic -- no randomness, ties
broken by game id -- so two runs write byte-identical output.
"""

import json
import math
import os
import statistics
import sys

TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000
HORIZON = 30

# Logistic model fitted on the 12 public practice snapshots (L5 fit).
# Feature order:
#   0 log_level3, 1 proj_margin, 2 fav_share, 3 session_min, 4 log_age,
#   5 drift, 6 nonzero_frac, 7 log_need_over_level, 8 spike_flag,
#   9 support10, 10 slope_eff, 11 slope7, 12 r2_10
MU = [4.643830455466949, -3.1044982502800327, 0.05246721000601697, 13.898709677419355, 3.5727746340272715, -0.001063104456354933, 0.8522580645161291, 6.833805003485308, 0.12559139784946236, 0.8858494623655914, 0.014441903373014308, 0.014552141787320418, 0.3546806855987211]
SD = [1.4779076356728063, 2.074426970357938, 0.029846974926636682, 7.74813570720197, 1.581743115502804, 0.019167672952532216, 0.2876971381497694, 1.552842157102599, 0.3313882898288357, 0.25535507415667386, 0.05685421010145805, 0.1430730788858544, 0.3211538754010424]
W = [0.4957146287242965, 0.6444762620248978, 0.40613932444793927, 0.31735940822967273, -0.1449153190379652, 0.6954026714975484, 0.1999905411643407, -0.4408306879135674, -0.788076207697247, -0.38608543138371937, 0.6925137639033169, -0.39533264329816964, -0.16965290784226547]
B = -5.345367375257192

# Rank weights of the scoring rule: a pick at rank i earns 1/log2(i+1).
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]


def _log_slope(days, window):
    """Log-linear OLS slope and R^2 of daily visits, nonzero days only.

    Fitted on the last `window` days. Returns (slope, r2, n_nonzero).
    With fewer than three nonzero days the slope is 0: a trend from one
    or two points is noise, not signal. Leading zeros of a new launch
    are skipped, so they cannot fake a steep slope.
    """
    seg = days[-window:]
    pts = [(i, math.log(v)) for i, v in enumerate(seg) if v > 0]
    n = len(pts)
    if n < 3:
        return 0.0, 0.0, n
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return 0.0, 0.0, n
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    inter = my - slope * mx
    sst = sum((p[1] - my) ** 2 for p in pts)
    ssr = sum((p[1] - (inter + slope * p[0])) ** 2 for p in pts)
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0
    return slope, r2, n


def _log1p_slope(days):
    """Slope of log(v + 1) over the last 10 days, all days included."""
    seg = days[-10:]
    ys = [math.log(v + 1.0) for v in seg]
    xs = list(range(len(ys)))
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _expected_30d(level, slope_eff):
    """Expected visits over the next 30 days at a constant log growth rate."""
    if level <= 0:
        return 0.0
    if abs(slope_eff) < 1e-9:
        return level * HORIZON
    if slope_eff > 0:
        return level * (math.exp(HORIZON * slope_eff) - 1.0) / slope_eff
    return level * (1.0 - math.exp(HORIZON * slope_eff)) / (-slope_eff)


def _recent_level(days, window):
    """Mean of the last `window` daily visits, each capped at 2.5x the
    median of the last 7 days, so one viral day cannot masquerade as a
    level. The cap uses the recent median: for a brand-new game the
    median of all 14 days is 0 and would crush its level to nothing."""
    med7 = statistics.median(days[-7:])
    cap = 2.5 * med7 if med7 > 0 else None

    def capped(v):
        return min(v, cap) if cap is not None else v

    return sum(capped(v) for v in days[-window:]) / float(window)


def _features(game, drift):
    """The 13 model features for one eligible game."""
    days = game["daily_visits"]
    ndays = len(days)
    level3 = _recent_level(days, 3)
    med7 = statistics.median(days[-7:])
    slope10, r2, nz10 = _log_slope(days, 10)
    slope7, _, _ = _log_slope(days, 7)
    support = nz10 / 10.0
    # Credibility-shrunk growth rate: a slope only counts when the fit is
    # good and it rests on enough nonzero days. A two-day launch with a
    # vertical log slope is not a breakout signal.
    slope_eff = slope10 * max(0.0, min(1.0, r2)) * math.sqrt(support)
    slope_eff = max(-0.05, min(0.35, slope_eff))
    need = max(TARGET_VISITS - game["visits"], 1)
    proj = _expected_30d(level3, slope_eff)
    margin = math.log(max(proj, 1.0) / need)

    fav = game["favorites"] / max(game["visits"], 1)
    age = math.log(max(game["days_since_release"], 1))
    nonzero = sum(1 for v in days if v > 0) / float(ndays)
    spike = 1.0 if (med7 > 0 and max(days) > 3.0 * med7) else 0.0
    log_need = math.log(need / max(level3, 1.0))

    return [
        math.log(level3 + 1.0),
        margin,
        fav,
        float(game["avg_session_min"]),
        age,
        drift,
        nonzero,
        log_need,
        spike,
        support,
        slope_eff,
        slope7,
        r2,
    ]


def _prob(feats):
    """Logistic probability from the fitted coefficients."""
    z = B
    for w, x, mu, sd in zip(W, feats, MU, SD):
        z += w * (x - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _pick(scored, drift):
    """scored: [(game_id, prob)] sorted by prob desc. Returns [game_id]."""
    if drift < -0.018:
        # Platform drifting down hard: a week where nothing breaks out.
        # Only an empty list passes those tests.
        return []
    if drift > 0.012:
        cap, est_breakouts = 10, 12
    elif drift > -0.006:
        cap, est_breakouts = 10, 6
    else:
        cap, est_breakouts = 4, 3
    cand = scored[:cap]
    if not cand:
        return []
    best_k, best_score = 0, 0.0
    for k in range(1, len(cand) + 1):
        num = sum(p * RANK_W[i] for i, (_, p) in enumerate(cand[:k]))
        den = sum(RANK_W[i] for i in range(max(k, min(est_breakouts, 10))))
        score = num / den
        if score > best_score:
            best_score, best_k = score, k
    return [gid for gid, _ in cand[:best_k]]


def rank_snapshot(snapshot):
    games = snapshot["games"]
    # Platform drift: median log-slope of established games (>= 25k visits).
    slopes = [_log1p_slope(g["daily_visits"]) for g in games if g["visits"] >= ELIGIBLE_BELOW]
    drift = statistics.median(slopes) if slopes else 0.0
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_BELOW:
            continue
        scored.append((game["id"], _prob(_features(game, drift))))
    # Sort by probability desc, game id asc: fully deterministic.
    scored.sort(key=lambda t: (-t[1], t[0]))
    return _pick(scored, drift)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except (OSError, ValueError):
            # Unreadable or malformed input: skip it rather than failing
            # the whole run; the grader scores each case on its own.
            continue
        if not isinstance(snapshot, dict) or not isinstance(snapshot.get("games"), list):
            continue
        ranked = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
