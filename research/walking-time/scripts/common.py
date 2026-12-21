"""Shared helpers for the paper's table and figure scripts: data loading, style, saving."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"


def write_table(stem, text, tex=None):
    """Write a Markdown table to tables/<stem>.md and its LaTeX form to tables/<stem>.tex
    (converted from the Markdown unless the script passes its own tex)."""
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{stem}.md").write_text(text, encoding="utf-8")
    (TABLES / f"{stem}.tex").write_text(tex or md_table_to_tex(text), encoding="utf-8")


def tex_escape(cell):
    """Escape LaTeX specials in a cell and turn **bold** into \\textbf."""
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
        ("$", r"\$"),
    ):
        cell = cell.replace(a, b)
    return re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", cell)


def md_table_to_tex(text):
    """Convert a Markdown table followed by a note paragraph into a booktabs
    tabular (shrunk to the line width if wider) and a footnotesize note, for
    \\input inside a table float; needs booktabs and adjustbox."""
    lines = text.strip().splitlines()
    rows = [ln for ln in lines if ln.startswith("|")]
    note = " ".join(ln.strip() for ln in lines if ln.strip() and not ln.startswith("|"))
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, sep, body = cells[0], cells[1], cells[2:]
    align = "".join("r" if s.endswith(":") else "l" for s in sep)
    out = [
        r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
        " & ".join(r"\textbf{" + tex_escape(c) + "}" for c in head) + r" \\",
        r"\midrule",
    ]
    out += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in body]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        out += [
            r"\par\smallskip",
            r"{\footnotesize\raggedright " + tex_escape(note) + r"\par}",
        ]
    return "\n".join(out) + "\n"
