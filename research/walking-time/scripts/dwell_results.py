"""Generate primary tables and figure from the frozen test runs."""

import json

from common import FIGURES, ROOT, TABLES, plt


def main():
    d = json.loads((ROOT / "data/dwell_test.json").read_text())
    # Every rule again, after one population scale factor fitted off the test hikes.
    boost = json.loads((ROOT / "data/dwell_boost.json").read_text())
    # The reference calibration of the same model is reported in the appendix.
    labels = {
        "candidate": "Three-rate model",
        "naismith": "Naismith",
        "langmuir": "Langmuir",
        "tobler93": "Tobler",
        "rees": "Rees",
        "swiss": "Swiss signposts",
        "din_hike": "DIN 33466",
    }
    lines = [
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Published constants} & \multicolumn{4}{c}{One population factor} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        r"Model & Median & 95\% interval & P90 & Short & Factor & Median & 95\% interval & Short \\",
        r"\midrule",
    ]
    for key, label in labels.items():
        c = d["all"]["cells"][key]
        a, b = c["ci"]
        # The three-rate model is already fitted to these uploaders and stays as frozen.
        scaled = "--- & --- & --- & ---"
        if key != "candidate":
            name = "din" if key == "din_hike" else key
            s = boost["scaled_rules"]["cells"][name]
            lwr, upr = s["ci"]
            scaled = (
                f"{boost['rule_scales'][name]:.2f} & {s['median']:.2f} & "
                f"[{lwr:.2f}, {upr:.2f}] & {s['under20']:.2f}"
            )
        lines.append(
            f"{label} & {c['median']:.2f} & [{a:.2f}, {b:.2f}] & {c['p90']:.2f} & "
            f"{c['under20']:.2f} & {scaled} " + r"\\"
        )
    (TABLES / "dwell_models.tex").write_text(
        "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", ""])
    )
    cells = d["chronological"]["cells"]
    lines = [
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"History & Median & 95\% interval & 90th percentile & Gain [95\% interval] \\",
        r"\midrule",
    ]
    for n, c in cells.items():
        a, b = c["ci"]
        lwr, upr = c["gain_ci"]
        gain = f"{c['gain_vs_first']:.2f} [{lwr:.2f}, {upr:.2f}]" if n != "0" else "---"
        lines.append(
            f"{n} & {c['median']:.2f} & [{a:.2f}, {b:.2f}] & {c['p90']:.2f} & {gain} " + r"\\"
        )
    (TABLES / "dwell_curve.tex").write_text(
        "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])
    )
    fig, ax = plt.subplots(figsize=(6, 2.95), layout="constrained")
    xs = list(map(int, cells))
    for label, key, color, marker in [
        ("Three rates", "candidate", "#125a83", "o"),
        ("One pace factor", "scalar", "#b04917", "s"),
    ]:
        values = [d["paired_" + str(n)]["cells"][key] for n in xs]
        ax.plot(xs, [c["median"] for c in values], marker=marker, label=label, color=color)
        if key == "candidate":
            ax.fill_between(
                xs,
                [c["ci"][0] for c in values],
                [c["ci"][1] for c in values],
                color=color,
                alpha=0.14,
                linewidth=0,
            )
    ax.set(
        xticks=xs,
        xlabel="Earlier recordings used for calibration",
        ylabel="Median absolute relative error (%)",
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "dwell_curve.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
