"""Generate the expanded manuscript's tables and diagnostic figures from aggregate results."""

import json

import numpy as np
from common import FIGURES, ROOT, TABLES, plt

BLUE = "#125a83"
RUST = "#b04917"
GREEN = "#187860"
PURPLE = "#74539a"


def read(key):
    return json.loads((ROOT / "data" / f"dwell_{key}.json").read_text())


def table(name, head, rows):
    def row(values):
        assert len(values) == len(head)
        return " & ".join(map(str, values)) + r" \\"

    lines = [
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}",
        r"\toprule",
        row(head),
        r"\midrule",
    ]
    for values in rows:
        lines.append(row(values) if values else r"\midrule")
    (TABLES / f"d3_{name}.tex").write_text(
        "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", ""])
    )


def fmt(x):
    return f"{x:.2f}"


def ci(c):
    return "[" + ", ".join(map(fmt, c["ci"])) + "]"


def tables(d):
    m = read("boost")
    pop = d["groups"]
    rows = []
    for group, names in [
        ("source", dict(osm="OSM crawl", dump2013="OSM dump", hikr="hikr.org")),
        ("dem_src", dict(italy="Italian DEM", cop30="GLO-30", mixed="Mixed DEM")),
    ]:
        for key, label in names.items():
            a = pop[group][key]
            r = a["result"]
            rows.append(
                [
                    label,
                    *[
                        f"{x:,}"
                        for x in [a["hikes"], a["hikers"], a["pieces"], r["targets"], r["hikers"]]
                    ],
                ]
            )
        rows.append(None)
    rows.append(["Total", "13,462", "1,955", "1,498,292", "6,209", "981"])
    table(
        "sources", ["Sample", "Hikes", "Uploaders", "Pieces", "Test hikes", "Test uploaders"], rows
    )
    grid = read("grid")
    rows = []
    for key in [
        "k1",
        "k1.5",
        "k2",
        "k3",
        "k4",
        "k5",
        "k8",
        "max",
        "free",
        "no_alt",
        "no_bonus",
        "fit_bonus",
    ]:
        p = grid["fits"][key]["p"]
        label = {
            "max": "Maximum",
            "free": "Free exponent",
            "no_alt": "No altitude",
            "no_bonus": "No bonus",
            "fit_bonus": "Free bonus",
        }.get(key, "Fixed")
        med = [grid["population"]["cells"][key]["median"]] + [
            grid["curves"][key]["cells"][k]["median"] for k in ("1", "10")
        ]
        rows.append(
            [
                label,
                "$\\infty$" if key == "max" else fmt(p[0]),
                round(p[1]),
                round(p[3]),
                fmt(grid["grade"][key][0]),
                *map(fmt, med),
            ]
        )
        if key == "max":
            rows.append(None)
    table(
        "shape",
        ["Fit", "$k$", "$v_u$", "$v_d$", "Steep descent ratio", "No history", "One", "Ten"],
        rows,
    )
    rows = []
    for k, label in [
        ("blend", "Blend"),
        ("grade", "Trees, grade"),
        ("geometry", "Trees, route"),
        ("tags", "Trees, route and tags"),
    ]:
        c = m["population"]["cells"][k]
        rows.append(
            [
                label,
                fmt(c["median"]),
                ci(c),
                fmt(c["p90"]),
                fmt(c["under20"]),
                *[fmt(m[n]["cells"][k]["median"]) for n in ("1", "10")],
            ]
        )
    table("boost", ["Model", "Median", r"95\% interval", "P90", "Short", "One", "Ten"], rows)
    rows = []
    for group, names in [
        ("dem_src", dict(italy="Italian DEM", cop30="GLO-30", mixed="Mixed DEM")),
        ("source", dict(osm="OSM crawl", dump2013="OSM dump", hikr="hikr.org")),
        (
            "region",
            dict(
                aosta="Aosta Valley",
                piemonte_n="Northern Piedmont",
                piemonte_w="Western Piedmont",
                lombardia="Lombardy",
                trentino_aa="Trentino-South Tyrol",
                dolomiti_est="Eastern Dolomites",
                apennines_n="Northern Apennines",
                apennines_c="Central Apennines",
                ch_alps="Swiss Alps",
                fr_alps="French Alps",
                at_tirol="Tyrol",
                at_east="Eastern Austria",
                de_bavaria="Bavarian Alps",
                si_julian="Julian Alps",
                pyrenees="Pyrenees",
                other="Other regions",
            ),
        ),
        (
            "duration",
            {
                "under2": "Predicted under 2 h",
                "2to3": "2 to 3 h",
                "3to4.5": "3 to 4.5 h",
                "4.5to6": "4.5 to 6 h",
                "over6": "6 h or more",
            },
        ),
    ]:
        if rows:
            rows.append(None)
        for key, label in names.items():
            a = pop[group][key]
            r = a["result"]
            c = r["cells"]
            rows.append(
                [
                    label,
                    r["targets"],
                    r["hikers"],
                    fmt(c["blend"]["median"]),
                    ci(c["blend"]),
                    fmt(a["signed"]).replace("-", "$-$"),
                    fmt(c["blend"]["under20"]),
                    fmt(c["tobler93"]["median"]),
                    fmt(c["naismith"]["median"]),
                ]
            )
    table(
        "transfer",
        [
            "Group",
            "Hikes",
            "Uploaders",
            "Blend",
            r"95\% interval",
            "Signed",
            "Short",
            "Tobler",
            "Naismith",
        ],
        rows,
    )
    rows = []
    for k, label in [
        ("personal", "Three rates"),
        ("blend", "Blend, one factor"),
        ("tags", "Trees, one factor"),
        ("tobler93", "Tobler"),
        ("naismith", "Naismith"),
        ("langmuir", "Langmuir"),
        ("rees", "Rees"),
        ("swiss", "Swiss signposts"),
        ("din", "DIN 33466"),
    ]:
        rows.append([label, *[fmt(m[n]["cells"][k]["median"]) for n in ("0", "1", "2", "5", "10")]])
    table("history", ["Model", "None", "One", "Two", "Five", "Ten"], rows)
    live = read("progress")
    rows = []
    for n in ("0", "10"):
        for f, r in live[n]["progress"].items():
            c = r["cells"]["updated"]
            rows.append(
                [
                    n,
                    f,
                    fmt(r["cells"]["unchanged"]["median"]),
                    fmt(c["median"]),
                    fmt(c["gain_vs_first"]),
                    ci({"ci": c["gain_ci"]}).replace("-", "$-$"),
                ]
            )
        if n == "0":
            rows.append(None)
    table(
        "live",
        ["History", r"Progress (\%)", "Unchanged", "Updated", "Gain", r"95\% interval"],
        rows,
    )


def finish(fig, key):
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(FIGURES / f"d3_{key}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def figures(d):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8.5})
    f, ax = plt.subplots(figsize=(6.1, 2.85), layout="constrained")
    c = read("model")
    x = np.arange(401)
    h = 60 / c["vref"]
    v = x * 60 / c["p"][1]
    for label, y, col, ls in [
        ("Sum", h + v, RUST, "--"),
        ("DIN combination", np.maximum(h, v) + 0.5 * np.minimum(h, v), GREEN, "-."),
        ("Blend, k = 5", (h**5 + v**5) ** 0.2, BLUE, "-"),
        ("Maximum", np.maximum(h, v), "#333333", ":"),
    ]:
        ax.plot(x, y, label=label, c=col, ls=ls, lw=2)
    ax.set(xlabel="Ascent per horizontal kilometre (m)", ylabel="Time (min)", xlim=(0, 400))
    ax.legend(frameon=False, loc="upper left")
    finish(f, "blend")
    f, ax = plt.subplots(figsize=(6.45, 3.2), layout="constrained")
    for key, label, color, m in [
        ("naismith", "Naismith", RUST, "s"),
        ("tobler93", "Tobler", GREEN, "^"),
        ("rees", "Rees", PURPLE, "D"),
        ("blend", "Three rates", BLUE, "o"),
    ]:
        ax.plot(d["s"]["ratio"][key], label=label, c=color, marker=m, ms=4, lw=1.8)
    ax.axhline(1, c="#333333", lw=0.8, ls="--")
    ax.set_xticks(
        range(11),
        [
            "<−40",
            "−40 to −30",
            "−30 to −20",
            "−20 to −10",
            "−10 to −3",
            "−3 to 3",
            "3 to 10",
            "10 to 20",
            "20 to 30",
            "30 to 40",
            "≥40",
        ],
        rotation=30,
        ha="right",
    )
    ax.set(xlabel="Grade (%)", ylabel="Observed / predicted time")
    ax.legend(frameon=False, ncol=2)
    finish(f, "grade")
    f, ax = plt.subplots(figsize=(6.3, 2.95), layout="constrained")
    for key, label, color, m in [
        ("no_alt", "Altitude term removed", RUST, "s"),
        ("blend", "Three-rate model", BLUE, "o"),
    ]:
        ax.plot(d["elev"]["ratio"][key], label=label, c=color, marker=m, lw=2)
    ax.axhline(1, c="#333333", lw=0.8, ls="--")
    ax.set_xticks(
        range(7),
        ["<500", "500–999", "1000–1499", "1500–1999", "2000–2499", "2500–2999", "≥3000"],
        fontsize=8,
    )
    ax.set(xlabel="Elevation at end of piece (m)", ylabel="Observed / predicted time")
    ax.legend(frameon=False)
    finish(f, "altitude")
    c = read("cleaning")
    f, axes = plt.subplots(1, 2, figsize=(6.45, 2.85), layout="constrained", sharey=True)
    for ax, key, title in zip(
        axes, ["all", "down"], ["All grades", "Descents steeper than 20%"], strict=True
    ):
        for k, label, col in [
            ("previous", "Speed-threshold filtering", RUST),
            ("dwell", "Spatial dwell detection", BLUE),
        ]:
            v = np.array(c[k][key])
            ax.stairs(
                100 * v / v.sum() / np.diff(c["edges"]),
                c["edges"],
                label=label,
                color=col,
                lw=1.8,
                linestyle="--" if k == "previous" else "-",
            )
        ax.axvline(1.8, c="#555555", ls=":", lw=1)
        ax.set(xlabel="Piece speed (km/h)", title=title, xlim=(0, 8))
    axes[0].set_ylabel("Density (% per km/h)")
    f.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
    )
    finish(f, "cleaning")
    t = d["tails"]
    f, axes = plt.subplots(1, 2, figsize=(6.45, 3.05), layout="constrained", sharey=True)
    for ax, key, title in zip(
        axes, ["absolute", "short"], ["Either direction", "Underestimates only"], strict=True
    ):
        for k, label, col, ls in [
            ("blend", "Three rates", BLUE, "-"),
            ("tobler93", "Tobler", GREEN, "--"),
            ("swiss", "Swiss", RUST, "-."),
            ("din", "DIN", PURPLE, ":"),
        ]:
            ax.plot(t["cutoffs"], t[key][k], label=label, c=col, ls=ls, lw=1.9)
        ax.set(xlabel="Error threshold (%)", title=title, xlim=(5, 60), ylim=(-2, 102))
        ax.axvline(20, c="#555555", ls=":", lw=1)
    axes[0].set_ylabel("Hikes beyond threshold (%)")
    axes[1].legend(frameon=False)
    finish(f, "tails")


def main():
    d = read("diagnostics")
    tables(d)
    figures(d)


if __name__ == "__main__":
    main()
