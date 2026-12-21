"""Supplementary walking-time validation. Run with OPENBLAS_NUM_THREADS=1 on the lab host."""

import gzip
import json
import re
from datetime import date
from multiprocessing import get_context

import numpy as np
import pandas as pd
import time_model_bench as bench

DEPTHS = (0, 1, 2, 5, 10)
OUTPUT = bench.WORK / "validation.json"
DAY = re.compile(rb"<time>(\d{4}-\d{2}-\d{2})T")


def dates(path):
    """Use UTC recording days, never upload times. Exclude missing or implausible dates."""
    try:
        with gzip.open(path, "rb") as f:
            days = DAY.findall(f.read())
        start, end = [date.fromisoformat(x.decode()) for x in (min(days), max(days))]
        if date(1991, 1, 1) <= start <= end <= date(2026, 12, 16):
            return start, end
    except (OSError, EOFError, ValueError):
        pass
    return None


def plans(test, spans):
    """Keep targets fixed across depths, with nested prefixes of a single history."""
    rng = np.random.default_rng(42)
    out = {"random": [], "chronological": [], "one_previous": [], "first_pair": []}
    for _, group in test.groupby("uid"):
        ids = group.index.to_list()
        if len(ids) >= 11:
            for i in rng.permutation(ids)[:4]:
                out["random"].append((i, rng.permutation([j for j in ids if j != i])[:10]))
        ordered = sorted((i for i in ids if spans.get(i)), key=lambda i: spans[i][1], reverse=True)
        if len(ordered) >= 2 and spans[ordered[-1]][1] < spans[ordered[-2]][0]:
            out["first_pair"].append((ordered[-2], ordered[-1:]))
        for key, count in (("chronological", 10), ("one_previous", 1)):
            eligible = []
            for i in ordered:
                prior = [j for j in ordered if spans[j][1] < spans[i][0]]
                if len(prior) >= count:
                    eligible.append((i, prior[:count]))
                if len(eligible) == 4:
                    break
            out[key].extend(eligible)
    return out


def bootstrap(uids, values):
    """One row per target, one column per model or history depth. Paired cluster resampling."""
    groups = {}
    for i, uid in enumerate(uids):
        groups.setdefault(uid, []).append(i)
    if len(groups) < 10:
        raise ValueError("Too few hikers for release")
    rows = list(groups.values())
    rng = np.random.default_rng(12)
    return np.array(
        [
            np.median(
                values[np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])],
                axis=0,
            )
            for _ in range(1000)
        ]
    )


def interval(a):
    """Return the 2.5th and 97.5th percentiles of a, rounded to three places."""
    return np.round(np.percentile(a, [2.5, 97.5]), 3).tolist()


def scores(uids, ratios):
    """All columns share the same targets. Gains are differences of medians in percentage points."""
    names = list(ratios)
    r = np.column_stack(list(ratios.values()))
    if not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("Invalid prediction")
    err = 100 * np.abs(r - 1)
    draws = bootstrap(uids, err)
    med = np.median(err, axis=0)
    cells = {}
    for i, name in enumerate(names):
        cells[name] = dict(
            median=round(float(med[i]), 3),
            ci=interval(draws[:, i]),
            p90=round(float(np.percentile(err[:, i], 90)), 3),
            under20=round(100 * float(np.mean(r[:, i] < 0.8)), 3),
            gain_vs_first=round(float(med[0] - med[i]), 3),
            gain_ci=interval(draws[:, 0] - draws[:, i]),
        )
        if i:
            cells[name].update(
                gain_vs_previous=round(float(med[i - 1] - med[i]), 3),
                step_ci=interval(draws[:, i - 1] - draws[:, i]),
            )
    return dict(hikers=len(set(uids)), targets=len(uids), cells=cells)


def evaluate(rule):
    """Fit the combination rule on the training hikes and return its test scores."""
    free = bench.BASE + [7]
    combination = rule
    if rule == "no_altitude":
        combination, free = "blend", bench.BASE
    elif rule != "blend":
        free = free[1:]
    model, vref, p, _, _ = bench.fit_population(data, hikes, free, combination)
    mu = np.log([vref, *bench.pop_rates(p, vref, vref)])
    params = {bench.NAMES[j]: round(float(p[j]), 6) for j in free}
    results = {}
    for key, cases in cohorts.items():
        if key != "chronological" and rule != "blend":
            continue
        modes = ["full"]
        if rule == "blend" and key == "chronological":
            modes.extend(["scalar", "unpenalised"])
        depths = (0, 1) if key in ("one_previous", "first_pair") else DEPTHS
        for mode in modes:
            rows = []
            for target, history in cases:
                x = bench.sl(data, [ranges[target]])
                row = [model(x, vref).sum()]
                for n in depths[1:]:
                    pool = bench.sl(data, [ranges[i] for i in history[:n]])
                    q = bench.fit_personal(model, pool, mu, mode)
                    row.append(model(x, None, q).sum())
                rows.append(np.array(row) / x["t"].sum())
            results[key, mode] = np.array(rows)
    bench.log("Scored", rule)
    return rule, params, results


def repeatability():
    """Report day-floor repeatability for the original, forward-only and strict matching rules."""
    out = {}
    for name, options in [
        ("original", {}),
        ("forward", dict(reverse=False)),
        ("strict", dict(reverse=False, tolerance=15, length_tol=0.02)),
    ]:
        routes, owners, deviations = bench.day_floor(data, hikes, details=True, **options)
        out[name] = dict(
            routes=routes,
            hikes=len(owners),
            hikers=len(set(owners)),
            median=round(float(np.median(deviations)), 3),
            ci=interval(bootstrap(owners, deviations)),
        )
    return out


def classic(key, cases):
    """Same median pace correction as the main benchmark, now on earlier recordings only."""
    total = bench.BASELINES[key][1]
    ratios = {i: total(data["s"][a:b]) / data["t"][a:b].sum() for i, (a, b) in ranges.items()}
    return np.array(
        [
            [ratios[i]]
            + [ratios[i] * np.median([1 / ratios[j] for j in history[:n]]) for n in DEPTHS[1:]]
            for i, history in cases
        ]
    )


def main():
    """Run the chronological validation and write the results."""
    global data, hikes, ranges, cohorts
    data, hikes = bench.load("c0")
    hikes = hikes[hikes.test < 2]
    test = hikes[hikes.test == 1]
    ranges = {i: (h.a, h.b) for i, h in test.iterrows()}
    files = (
        pd.read_csv(bench.WORK / "tracks.csv", usecols=["track_id", "file"])
        .drop_duplicates("track_id")
        .set_index("track_id")
        .file
    )
    spans = {i: dates(files.get(h.track_id, "")) for i, h in test.iterrows()}
    cohorts = plans(test, spans)
    bench.log("Cohorts", {key: len(rows) for key, rows in cohorts.items()})
    out = dict(
        dated=sum(bool(s) for s in spans.values()),
        held_out=len(test),
        fits={},
        curves={},
        comparisons={},
    )
    with get_context("fork").Pool(3) as pool:
        runs = pool.map(evaluate, ["blend", "maximum", "din", "sum", "no_altitude"])
    comparisons = {}
    for rule, params, results in runs:
        out["fits"][rule] = params
        for (key, mode), r in results.items():
            users = [test.at[i, "uid"] for i, _ in cohorts[key]]
            if rule == "blend" and mode == "full":
                out["curves"][key] = scores(
                    users, dict(zip(DEPTHS[: r.shape[1]], r.T, strict=True))
                )
            if key == "chronological":
                comparisons[rule if mode == "full" else mode] = r
    users = [test.at[i, "uid"] for i, _ in cohorts["chronological"]]
    for key in ("tobler93", "naismith", "langmuir", "rees", "swiss", "din_hike"):
        comparisons["published_" + key] = classic(key, cohorts["chronological"])
    for j, depth in enumerate(DEPTHS):
        out["comparisons"][depth] = scores(users, {k: v[:, j] for k, v in comparisons.items()})
    out["repeatability"] = repeatability()
    OUTPUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
