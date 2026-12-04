#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to reach 100k visits.

Reads one snapshot (/input/<id>.in, or argv[1]) and writes a ranked list
of at most 10 eligible game ids to /output/<id>.out (or argv[2]).

Method: two fitted scorers, both trained on the 12 public practice
snapshots (leave-one-snapshot-out DCG 0.65 mean, 8/9 breakout weeks >=
0.4, all 3 no-breakout weeks answered with an empty list):
  * a logistic model on 15 per-game features (growth slope, recent
    level, spike penalty, favorites share, session length, age), and
  * a ridge model predicting log(actual 30-day visits / visits needed).
Games are ranked by the sum of their two rank positions (equal weight).
The week kind is read off the big games' median 7-day drift, which
separates the four week kinds cleanly in the practice data; it sets
how many picks to list (0 for a no-breakout week, 3 quiet, 4 normal,
10 viral). Pure stdlib, deterministic, no network, no randomness.
"""
import json
import math
import os
import statistics
import sys

# Fitted on the 12 public practice snapshots (see README for the recipe).
MU = [4.712229, 4.624823, 11.446982, 0.014945, 1.182269, 1.595789,
      0.052467, 1.389871, 3.572775, 0.494795, 1.142664, 4.727516,
      117.414403, -3.452491, 6.543975]
SD = [1.546112, 1.50224, 0.071477, 0.085962, 0.489785, 1.653361,
      0.029847, 0.774814, 1.581743, 0.38094, 0.647006, 1.571009,
      588.454567, 1.584297, 1.539383]
LOGW = [0.331988, 0.20404, 0.296891, 0.912728, 0.240257, -0.337117,
        0.336504, 0.240079, -0.208631, -0.23924, -0.770407, 0.751501,
        -0.067404, 0.177285, 0.19674]
LOGB = -4.681171
# Last coefficient is the intercept.
RIDGEW = [-0.389007, 0.147222, -0.026621, 0.559553, 0.095113, -0.126367,
          0.054255, 0.061628, -0.46823, -0.294082, -0.620756, 0.926244,
          -0.005449, 0.448153, 0.409972, -3.438779]

KMAP = {"none": 0, "quiet": 3, "normal": 4, "viral": 10}


def features(g):
    d = g["daily_visits"]
    n = len(d)
    v = g["visits"]
    need = 100000 - v
    nz = [i for i, x in enumerate(d) if x]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first = sum(d[:7]) / 7.0 if n >= 7 else sum(d) / float(n)
    if len(nz) >= 3:
        xs = [float(i) for i in nz]
        ys = [math.log(d[i] + 1.0) for i in nz]
        xm = sum(xs) / len(xs)
        ym = sum(ys) / len(ys)
        den = sum((x - xm) ** 2 for x in xs)
        slope = (sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
                 if den > 0 else 0.0)
    else:
        slope = 0.0
    med = statistics.median([d[i] for i in nz]) if nz else 0
    fav = g["favorites"] / float(v if v else 1)
    cov = last7 / max(1.0, need / 30.0)
    return [
        math.log1p(last3),
        math.log1p(last7),
        math.log(need),
        slope,
        last3 / max(1.0, last7),
        math.log1p(last7 / max(1.0, first)),
        fav,
        g["avg_session_min"] / 10.0,
        math.log(g["days_since_release"]),
        len(nz) / float(max(1, g["days_since_release"])),
        math.log1p(max(d) / max(1.0, med)),
        math.log1p(d[-1]),
        sum(d[-3:]) / float(max(1, sum(d[-6:-3]))),
        math.log(max(1e-6, cov)),
        math.log1p(sum(d[-7:])),
    ]


def scores(feat):
    z = [(f - m) / s for f, m, s in zip(feat, MU, SD)]
    lg = LOGB + sum(w * x for w, x in zip(LOGW, z))
    pl = 1.0 / (1.0 + math.exp(-lg)) if lg > -700 else 0.0
    pr = RIDGEW[-1] + sum(w * x for w, x in zip(RIDGEW[:-1], z))
    return pl, pr


def week_kind(games):
    big = [g for g in games if g["visits"] >= 25000]
    if not big:
        return "normal"
    ratios = []
    for g in big:
        d = g["daily_visits"]
        ratios.append(sum(d[-7:]) / float(max(1, sum(d[:7]))))
    medr = statistics.median(ratios)
    if medr < 0.90:
        return "none"
    if medr < 0.96:
        return "quiet"
    if medr < 1.10:
        return "normal"
    return "viral"


def rank(games):
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        pl, pr = scores(features(g))
        scored.append((g["id"], pl, pr))
    if not scored:
        return []
    by_log = sorted(scored, key=lambda t: (-t[1], t[0]))
    by_ridge = sorted(scored, key=lambda t: (-t[2], t[0]))
    rank_l = {t[0]: i for i, t in enumerate(by_log)}
    rank_r = {t[0]: i for i, t in enumerate(by_ridge)}
    scored.sort(key=lambda t: (rank_l[t[0]] + rank_r[t[0]], -t[1], t[0]))
    kind = week_kind(games)
    return [t[0] for t in scored[:KMAP[kind]]]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_path = sys.argv[1]
        out_path = None
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, names[0])
        out_path = None
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank(snap["games"])
    if out_path is None:
        stem = os.path.basename(in_path)
        stem = stem[:-3] if stem.endswith(".in") else stem
        out_path = os.path.join("/output", stem + ".out")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
