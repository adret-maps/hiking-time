"""The track lab summary (work/report.md) from tracks.csv and grade_speed.csv."""

import math

import numpy as np
import pandas as pd

BINS = np.arange(-0.45, 0.4501, 0.05)


def _num(df, cols):
    for c in cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _err_row(name, est, ref):
    ok = est.notna() & ref.notna() & (ref > 50)
    e = (est[ok] - ref[ok]) / ref[ok] * 100
    if e.empty:
        return f"| {name} | 0 | | | |"
    return f"| {name} | {len(e)} | {e.median():+.1f} % | {e.abs().median():.1f} % | {e.abs().quantile(0.9):.1f} % |"


def tobler_ratio(g):
    """Tobler's speed at grade `g` relative to flat (clamped to +-0.6), as the app computes it."""
    return math.exp(-3.5 * abs(max(-0.6, min(0.6, g)) + 0.05)) / math.exp(-3.5 * 0.05)


def build(tracks_csv, grades_csv, out):
    """Write the Markdown report at `out` from the tracks and grade/speed CSVs."""
    lines = ["# Track lab report", ""]
    df = pd.read_csv(tracks_csv, low_memory=False)
    numeric = [c for c in df.columns if c not in ("file", "source", "track_id", "creator", "class", "dem_src", "region", "hike", "timed", "has_pressure_ext", "legacy_pressure", "datum", "error")]
    df = _num(df, numeric)
    df["hike"] = df.get("hike").astype(str).str.lower() == "true" if "hike" in df else False

    lines += ["## Corpus", "", f"Files read: {len(df)}; errors: {int(df['error'].notna().sum()) if 'error' in df else 0}.", ""]
    tab = df.groupby(["source", "class"], dropna=False).agg(files=("file", "size"), hikes=("hike", "sum")).reset_index()
    lines += ["| source | elevation from | files | hikes |", "| --- | --- | ---: | ---: |"]
    lines += [f"| {r.source} | {r._2} | {r.files} | {int(r.hikes)} |" for r in tab.itertuples()]
    if "datum" in df:
        n_ell = int((df["datum"] == "ellipsoid?").sum())
        lines += ["", f"Tracks about 35-60 m above the DEM (ellipsoid heights, not sea level): {n_ell}."]
    hikes = df[df["hike"]]
    baro = hikes[hikes["class"] == "baro"]
    top = baro["creator"].fillna("").str.slice(0, 40).value_counts().head(8)
    if len(top):
        lines += ["", "Barometric hikes by creator: " + ", ".join(f"{k or '(none)'} {v}" for k, v in top.items()) + "."]

    # Climb against the barometer.
    lines += ["", "## Climb against barometric recordings", ""]
    smooth = hikes[hikes["class"] == "smooth"]
    if len(smooth) and "baro_ref2_up" in smooth:
        e = ((smooth["dem_rec_up"] - smooth["baro_ref2_up"]) / smooth["baro_ref2_up"] * 100).dropna()
        lines += [f"Smooth unlabelled hikes (barometer or another DEM, not used as reference): {len(smooth)}; the app's DEM climb is {e.median():+.1f} % against their altitude.", ""]
    if len(baro) and "baro_ref2_up" in baro:
        ref = baro["baro_ref2_up"]
        lines += [
            f"Reference: barometric altitude, 20 s median, 2 m dead band ({int(ref.notna().sum())} hikes, median climb {ref.median():.0f} m). "
            f"Dead band 1 m / 3 m instead moves the reference by {((baro['baro_ref1_up'] - ref) / ref * 100).median():+.1f} % / {((baro['baro_ref3_up'] - ref) / ref * 100).median():+.1f} % (the reference's own uncertainty).",
            "",
            "| estimate | hikes | median error | median abs error | p90 abs error |",
            "| --- | ---: | ---: | ---: | ---: |",
            _err_row("App, recording refined on DEM (50 m step, 5 m band)", baro.get("dem_rec_up"), ref),
            _err_row("App, planned route on DEM (50 m step, 3 m band)", baro.get("dem_plan_up"), ref),
            _err_row("App, on-device smoothing (50 m window, 10 m band) of this altitude", baro.get("rec_gain_up"), ref),
            _err_row("Raw altitude, every rise summed", baro.get("raw_gain_up"), ref),
            "",
            "DEM sweep (step m x dead band m, unrounded samples): median error / median abs error.",
            "",
        ]
        steps = sorted({int(c.split("_")[1]) for c in baro.columns if c.startswith("sw_")})
        thrs = sorted({int(c.split("_")[2]) for c in baro.columns if c.startswith("sw_")})
        lines += ["| step \\ band | " + " | ".join(f"{t} m" for t in thrs) + " |", "| --- |" + " ---: |" * len(thrs)]
        best = None
        for s in steps:
            cells = []
            for t in thrs:
                est = baro.get(f"sw_{s}_{t}")
                ok = est.notna() & ref.notna() & (ref > 50)
                e = (est[ok] - ref[ok]) / ref[ok] * 100
                if e.empty:
                    cells.append("")
                    continue
                cells.append(f"{e.median():+.0f} / {e.abs().median():.0f} %")
                if best is None or e.abs().median() < best[0]:
                    best = (e.abs().median(), s, t, e.median())
            lines.append(f"| {s} m | " + " | ".join(cells) + " |")
        if best:
            lines += ["", f"Lowest median abs error: {best[1]} m step, {best[2]} m band ({best[0]:.1f} %, bias {best[3]:+.1f} %)."]
    else:
        lines.append("No barometric hikes yet.")

    gps = hikes[hikes["class"] == "gps"]
    if len(gps) and "rec_gain_up" in gps:
        r = (gps["rec_gain_up"] / gps["dem_rec_up"]).replace([np.inf, -np.inf], np.nan).dropna()
        raw = (gps["raw_gain_up"] / gps["dem_rec_up"]).replace([np.inf, -np.inf], np.nan).dropna()
        lines += [
            "",
            "## GPS-only hikes (no reference yet: consensus is phase 3)",
            "",
            f"{len(gps)} hikes. On-device smoothing / DEM-refined climb: median {r.median():.2f} (p10 {r.quantile(0.1):.2f}, p90 {r.quantile(0.9):.2f}). "
            f"Raw GPS / DEM-refined: median {raw.median():.2f}.",
        ]

    # How far each device type's own reading strays from our planned climb
    # (D9/D10). Provisional: our planned climb is not the truth until phase 3.
    if "dem_plan_up" in hikes:
        lines += ["", "## Device readings around our planned climb (provisional)", "",
                  "Ratio of the climb a device type would show to the app's planned-route climb on the same line.", "",
                  "| elevation from | reading | hikes | p10 | p25 | p50 | p75 | p90 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for cls in ("baro", "smooth", "gps", "dem"):
            sub = hikes[hikes["class"] == cls]
            for col, label in (("raw_gain_up", "raw, every rise"), ("rec_gain_up", "Adret on-device smoothing")):
                if col not in sub:
                    continue
                r = (sub[col] / sub["dem_plan_up"]).replace([np.inf, -np.inf], np.nan).dropna()
                if len(r) >= 5:
                    q = r.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
                    lines.append(f"| {cls} | {label} | {len(r)} | " + " | ".join(f"{v:.2f}" for v in q) + " |")

    # Time.
    lines += ["", "## Walking time", ""]
    t = hikes[(hikes.get("pred_min_nofatigue", 0) > 0) & (hikes.get("actual_min", 0) > 0)].copy()
    if len(t):
        t["ratio"] = t["actual_min"] / t["pred_min_nofatigue"]
        t["climb_per_km"] = t["dem_rec_up"] / t["moving_km"]
        lines += [
            f"{len(t)} hikes. Moving time (rests removed) over the app's moving time at the default 3.8 km/h pace, no fatigue: "
            f"median {t['ratio'].median():.2f} (p10 {t['ratio'].quantile(0.1):.2f}, p90 {t['ratio'].quantile(0.9):.2f}). "
            f"The flat pace that would make each hike exact: p10 {t['pace_fit_kmh'].quantile(0.1):.1f}, median {t['pace_fit_kmh'].median():.1f}, p90 {t['pace_fit_kmh'].quantile(0.9):.1f} km/h.",
            "",
            "| climb per km | hikes | median actual / app | median fitted pace |",
            "| --- | ---: | ---: | ---: |",
        ]
        for lo, hi in ((0, 50), (50, 100), (100, 150), (150, 250), (250, 1000)):
            b = t[(t["climb_per_km"] >= lo) & (t["climb_per_km"] < hi)]
            if len(b):
                lines.append(f"| {lo}-{hi} m | {len(b)} | {b['ratio'].median():.2f} | {b['pace_fit_kmh'].median():.1f} km/h |")
        q = t["ratio"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        lines += ["", "Hikers' spread, actual / app moving time: " + ", ".join(f"p{int(k * 100)} {v:.2f}" for k, v in q.items()) + "."]
        if "source" in t:
            for src, sub in t.groupby("source"):
                lines.append(f"- {src}: {len(sub)} hikes, median {sub['ratio'].median():.2f}")
        rest = (t["elapsed_h"] - t["moving_h"]) / t["moving_h"] * 60
        lines += ["", f"Rests (elapsed minus moving, gaps over 5 min excluded) per hour walked: median {rest.median():.0f} min (the app assumes 10)."]

    # Grade curve.
    try:
        g = pd.read_csv(grades_csv)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        g = pd.DataFrame()
    if len(g):
        g = g[(g["speed_kmh"] > 0.3) & (g["speed_kmh"] < 9) & (g["grade"].abs() < 0.6)]
        lines += ["", "## Speed by grade (per hike relative to its own flat speed)", ""]
        for src in ("baro", "dem"):
            gs = g[g["grade_src"] == src]
            flat = gs[gs["grade"].abs() < 0.03].groupby("track_id")["speed_kmh"].agg(["median", "size"])
            flat = flat[flat["size"] >= 5]["median"]
            gs = gs[gs["track_id"].isin(flat.index)].copy()
            if gs.empty:
                continue
            gs["rel"] = gs["speed_kmh"] / gs["track_id"].map(flat)
            gs["bin"] = pd.cut(gs["grade"], BINS)
            per = gs.groupby(["bin", "track_id"], observed=True)["rel"].median().reset_index()
            agg = per.groupby("bin", observed=True)["rel"].agg(["median", "size"])
            lines += [
                f"Grade from {'the barometer' if src == 'baro' else 'the DEM'} ({gs['track_id'].nunique()} hikes, median flat speed {flat.median():.1f} km/h).",
                "",
                "| grade | hikes | observed | Tobler (app) |",
                "| --- | ---: | ---: | ---: |",
            ]
            for b, r in agg.iterrows():
                if r["size"] >= 5:
                    mid = b.mid
                    lines.append(f"| {mid * 100:+.0f} % | {int(r['size'])} | {r['median']:.2f} | {tobler_ratio(mid):.2f} |")
            lines.append("")
    out.write_text("\n".join(lines) + "\n")
