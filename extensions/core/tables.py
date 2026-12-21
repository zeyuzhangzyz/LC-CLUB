"""Reading case outputs and writing LaTeX tables in the format of the paper."""
import json
from decimal import Decimal
from pathlib import Path

import numpy as np


def load(results):
    """All case outputs of a directory, keyed by case id."""
    out = {}
    for path in sorted(Path(results).glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "case" in data and "results" in data:
            out[data["case"]["id"]] = data
    return out


def rows(results):
    """(case, result row) pairs of every policy in every case output of a directory."""
    for data in load(results).values():
        for row in data["results"]:
            yield data["case"], row, data


def regret_at(data, policy_id, rounds):
    return data["checkpoints"][str(rounds)][policy_id]


def mean_se(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), 0.
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def significant(value, digits=4):
    """`digits` significant digits, keeping trailing zeros; exact zero is 0."""
    return format(Decimal(f"{value:#.{digits}g}"), "f") if value else "0"


def pm(values, scale=1.):
    mean, se = mean_se(np.asarray(values, dtype=float) / scale)
    return f"${significant(mean)}\\pm{significant(se)}$"


def mark(cells, lower_is_better=True):
    """Bold the best and underline the second best of a column of numbers (returns LaTeX strings)."""
    order = sorted(set(cells.values()), reverse=not lower_is_better)
    out = {}
    for key, value in cells.items():
        text = significant(value)
        if value == order[0]:
            text = rf"\mathbf{{{text}}}"
        elif len(order) > 1 and value == order[1]:
            text = rf"\smash[b]{{\underline{{{text}}}}}"
        out[key] = f"${text}$"
    return out


def tabular(columns, header, body, caption, label, size=r"\scriptsize"):
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size,
             rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", *header, r"\midrule"]
    for row in body:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def write(text, out, name):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text)
    print(f"wrote {out / name}")
