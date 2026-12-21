"""Tables and plots of the main campaign (Tables 2, 3, 6-18 and Figures 1, 3-7) from the evidence of collect_main.py."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs/evidence/main"
TABLES = ROOT / "outputs/tables"
FIGURES = ROOT / "outputs/figures"
STEM = "campaign"
MAIN_ONLY = False
POLICIES = ["LinUCB", "Oracle", "CLUB", "SCLUB", "UniCLUB", "LC-CLUB-U_C0.5", "LC-CLUB-L_C0.5"]
# Table rows: exploration-heavy methods first, the Oracle reference last.
TABLE_ORDER = ["UniCLUB", "LC-CLUB-U_C0.5", "LinUCB", "CLUB", "SCLUB", "LC-CLUB-L_C0.5", "Oracle"]
CUMULATIVE_POLICIES = ["LinUCB", "CLUB", "SCLUB", "LC-CLUB-L_C0.5"]
CUMULATIVE_YLABEL = r"Cumulative regret ($\times 10^3$)"
LABELS = dict(zip(POLICIES, ["LinUCB", "Oracle", "CLUB", "SCLUB", "UniCLUB", "LC-CLUB-U", "LC-CLUB-L"]))
COLORS = dict(zip(POLICIES, ["#8c564b", "#9467bd", "#0072b2", "#e69f00", "#777777", "#009e73", "#d62728"]))
STYLES = dict(zip(POLICIES, ["--", ":", "-", "-.", "-", "--", "-"]))
SPACES = ["unit_sphere", "constructed_h2a4b4", "augmented_unit_sphere"]
NAMES = ["Raw sphere / Gaussian", "Constructed / Bernoulli", "Augmented sphere / Bernoulli"]
ARRIVALS = [("zipf", a) for a in [0., .5, 1., 1.5]] + [("sine", None)]
MAIN_SPACES = SPACES[:2]
MAIN_ARRIVALS = [("zipf", 0.), ("zipf", 1.), ("sine", None)]
BS = chr(92)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mean_se(values):
    values = np.asarray(values, dtype=float)
    assert values.shape[0] == 5
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(5))


def significant(value):
    """Four significant digits, preserving trailing zeros; exact zero is 0."""
    return format(Decimal(f"{value:#.4g}"), "f") if value else "0"


def pm(values, scale=1.):
    """Format both the mean and SE to four significant digits from raw values."""
    values = np.asarray(values, dtype=float) / scale
    mean, se = mean_se(values)
    if np.ptp(values) == 0:
        se = 0.
    return f"${significant(mean)}\\pm{significant(se)}$"


def main_cell(values, scale=1., exponent=0):
    """Round the unrounded mean to four significant digits; show exact zero as 0."""
    mean, _ = mean_se(np.asarray(values, dtype=float) / (scale * 10**exponent))
    formatted = significant(mean)
    factor = rf"\times10^{{{exponent}}}" if exponent else ""
    return f"${formatted}{factor}$"


def cell_value(cell):
    """Numeric value of a displayed main-table cell."""
    inner = cell.strip("$")
    if r"\times10^{" in inner:
        mantissa, exponent = inner.split(r"\times10^{")
        return float(mantissa) * 10**int(exponent.rstrip("}"))
    return float(inner)


def bold_best(rows, higher_is_better):
    """Bold the best displayed value in each column, excluding the Oracle reference; ties all bold."""
    for col in range(len(next(iter(rows.values())))):
        shown = {p: cell_value(cells[col]) for p, cells in rows.items() if p != "Oracle"}
        best = (max if higher_is_better(col) else min)(shown.values())
        for p, value in shown.items():
            if value == best:
                rows[p][col] = r"$\mathbf{" + rows[p][col].strip("$") + "}$"


def inputs():
    report = json.loads((EVIDENCE / "report.json").read_text())
    arrays = np.load(EVIDENCE / "curves.npz")
    records = json.loads((EVIDENCE / "records.json").read_text())
    mapping = {(r["arm_space"], r["arrival"], r["alpha"]): r["setting_id"] for r in report["summaries"]}
    curves = {(space, arrival, alpha, policy): arrays[mapping[space, arrival, alpha] + "__" + policy]
              for space in SPACES for arrival, alpha in ARRIVALS for policy in POLICIES
              if (space, arrival, alpha) in mapping}
    assert len(curves) in (42, 105) and all(a.shape == (5, 3701) for a in curves.values())
    structures = list(csv.DictReader((EVIDENCE / "structure_by_seed.csv").open()))
    return report, arrays["rounds"], curves, records, structures


def table(label, caption, columns, headings, rows, placement="!tp", colsep=3):
    return "\n".join([r"\begin{table}[" + placement + "]", r"\centering", r"\caption{" + caption + "}",
        r"\label{" + label + "}", r"\scriptsize", rf"\setlength{{\tabcolsep}}{{{colsep}pt}}",
        r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule", *headings, r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def extension_rows(folder, space):
    """Use the same per-seed aggregation as the individual extension renderers."""
    sys.path.insert(0, str(ROOT))
    from extensions.core.rows import collect

    rows = {}
    for label, name in [(r"\quad + pairwise pools", "pairwise"), ("Phase-LC-CLUB-L", "phase")]:
        data = collect(folder / name)
        entries = []
        for arrival in ("zipf_0", "zipf_1", "sine"):
            entry, = [v for (s, a, _), v in data.items() if s == space and a == arrival]
            entries.append(entry)
        rows[label] = ([main_cell(e["regret"], 1e3) for e in entries]
                       + [main_cell(e["last"]) for e in entries]
                       + [main_cell(np.array(e["f1"]) * 100) for e in entries])
    return rows


def render_tables(rounds, curves, records, structures, extensions=None):
    files = {}
    idx = int(np.flatnonzero(rounds == 99_000_000)[0])
    # Each environment table has one algorithm per row and three metric groups.
    # Main-text cells show means; the appendix retains complete mean +/- SE.
    # Both main-text tables share one float so they sit close together.
    main = [r"\begin{table}[!t]", r"\centering",
            r"\setlength{\abovecaptionskip}{2pt}", r"\setlength{\belowcaptionskip}{2pt}"]
    descriptions = [r"Raw unit sphere with Gaussian reward noise $\mathcal N(0,1)$",
                    "Constructed arm space with Bernoulli rewards"]
    for space, description, label in zip(MAIN_SPACES, descriptions,
                                 ["tab:long-horizon", "tab:long-horizon-constructed"]):
        if space != MAIN_SPACES[0]:
            main.append(r"\vspace{5pt}")
        main += [
            r"\caption{" + description + r": final results at $T=100$M. Bold marks the best value in each column other than the Oracle; ties are all bold.}",
            r"\label{" + label + "}",
            r"{\fontsize{8}{9}\selectfont", r"\setlength{\tabcolsep}{1.5pt}",
            r"\renewcommand{\arraystretch}{1.0}",
            r"\setlength{\aboverulesep}{1pt}", r"\setlength{\belowrulesep}{1.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}", r"\toprule",
            r"Algorithm & \multicolumn{3}{c}{\shortstack{Regret $R_T$ ($\times10^3$)}} & \multicolumn{3}{c}{\shortstack{Last-$1$M regret $\Delta$}} & \multicolumn{3}{c}{\shortstack{Final pair F1 (\%)}} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
            r" & $\alpha=0$ & $\alpha=1$ & Sine & $\alpha=0$ & $\alpha=1$ & Sine & $\alpha=0$ & $\alpha=1$ & Sine \\",
            r"\midrule"]
        rows = {}
        for p in TABLE_ORDER:
            cells = []
            for metric in (1, 2, 0):
                for a, alpha in MAIN_ARRIVALS:
                    x = curves[space, a, alpha, p]
                    if metric == 0:
                        raw = [100*float(r["f1"]) for r in structures if r["arm_space"] == space
                            and r["arrival"] == a and (r["alpha"] == "" if alpha is None else float(r["alpha"] or -1) == alpha)
                            and r["policy"] == p and r["metric_type"] == "effective" and int(r["round"]) == 100_000_000]
                        cells.append(main_cell(raw))
                    elif metric == 1:
                        cells.append(main_cell(x[:, -1], 1e3))
                    else:
                        cells.append(main_cell(x[:, -1] - x[:, idx], exponent=6 if p == "UniCLUB" else 0))
            rows[p] = cells
        # Columns 6--8 are pair F1 (higher is better); regret and increments are lower-is-better.
        if extensions:
            oracle = rows.pop("Oracle")
            rows.update(extension_rows(extensions, space))
            rows["Oracle"] = oracle
        bold_best(rows, lambda col: col >= 6)
        main += [" & ".join([LABELS.get(p, p), *rows[p]]) + r" \\" for p in rows]
        main += [r"\bottomrule", r"\end{tabular*}\par}"]
    main += [r"\vspace{-3pt}", r"\end{table}", ""]
    files["main.tex"] = "\n".join(main)
    if MAIN_ONLY:
        return files
    native_rows, calibration_rows = [], []
    for space, name in zip(SPACES, NAMES):
        rows = [[LABELS[p], *(pm(curves[space, a, alpha, p][:, -1], 1e3) for a, alpha in ARRIVALS)] for p in TABLE_ORDER]
        files[space + "_regret.tex"] = table("tab:u1000-" + space.replace("_", "-"),
            name + r": final pseudo-regret ($\times10^3$, mean $\pm$ SE); $u=1000$, $T=10^8$, five seeds.",
            "lrrrrr", [r"Method & Zipf $\alpha=0$ & $\alpha=0.5$ & $\alpha=1$ & $\alpha=1.5$ & Sine \\"], rows)
        f1_rows, window_rows = [], []
        for p in TABLE_ORDER:
            values, increments = [], []
            for a, alpha in ARRIVALS:
                raw = sorted([r for r in structures if r["arm_space"] == space and r["arrival"] == a
                    and (r["alpha"] == "" if alpha is None else float(r["alpha"] or -1) == alpha)
                    and r["policy"] == p and r["metric_type"] == "effective" and int(r["round"]) == 100_000_000], key=lambda r: int(r["seed"]))
                assert len(raw) == 5
                values.append(pm([100*float(r["f1"]) for r in raw]))
                idx = int(np.flatnonzero(rounds == 99_000_000)[0])
                x = curves[space, a, alpha, p]
                increments.append(pm(x[:, -1] - x[:, idx]))
            f1_rows.append([LABELS[p], *values]); window_rows.append([LABELS[p], *increments])
        files[space + "_f1.tex"] = table("tab:u1000-f1-" + space.replace("_", "-"),
            name + r": final effective-pair F1 (\%, mean $\pm$ SE). LC uses direct certified edges; CLUB/UniCLUB use component pairs; SCLUB uses set pairs.",
            "lrrrrr", [r"Method & Zipf $\alpha=0$ & $\alpha=0.5$ & $\alpha=1$ & $\alpha=1.5$ & Sine \\"], f1_rows, colsep=1.2 if space == "unit_sphere" else 3)
        files[space + "_windows.tex"] = table("tab:u1000-window-" + space.replace("_", "-"),
            name + r": final-$1$M pseudo-regret increments, $R(100\mathrm{M})-R(99\mathrm{M})$, for all seven methods (unscaled, five-seed mean $\pm$ SE). Endpoints are subtracted within each seed before aggregation.",
            "lrrrrr", [r"Method & Zipf $\alpha=0$ & $\alpha=0.5$ & $\alpha=1$ & $\alpha=1.5$ & Sine \\"], window_rows, colsep=2.8)
        intermediate = []
        for a, alpha in ARRIVALS:
            for p in ("LC-CLUB-U_C0.5", "LC-CLUB-L_C0.5"):
                cells = []
                for t in (1_000_000, 10_000_000, 50_000_000, 100_000_000):
                    raw = [100*float(r["f1"]) for r in structures if r["arm_space"] == space and r["arrival"] == a
                        and (r["alpha"] == "" if alpha is None else float(r["alpha"] or -1) == alpha)
                        and r["policy"] == p and r["metric_type"] == "effective" and int(r["round"]) == t]
                    cells.append(pm(raw))
                intermediate.append(["Sine" if a == "sine" else f"${alpha:g}$", LABELS[p], *cells])
        files[space + "_intermediate.tex"] = table("tab:u1000-intermediate-" + space.replace("_", "-"),
            name + r": LC direct-edge F1 at saved intermediate rounds (\%, mean $\pm$ SE).",
            "llrrrr", [r"Zipf $\alpha$ / Sine & Method & $10^6$ & $10^7$ & $5\times10^7$ & $10^8$ \\"], intermediate)
        for p in ("CLUB", "UniCLUB"):
            cells = []
            for a, alpha in ARRIVALS:
                raw = [100*float(r["f1"]) for r in structures if r["arm_space"] == space and r["arrival"] == a
                    and (r["alpha"] == "" if alpha is None else float(r["alpha"] or -1) == alpha)
                    and r["policy"] == p and r["metric_type"] == "raw_graph" and int(r["round"]) == 100_000_000]
                cells.append(pm(raw))
            native_rows.append([name.split(" / ")[0] + ": " + p, *cells])
        for a, alpha in ARRIVALS:
            cells = []
            for p in ("LC-CLUB-U_C0.5", "LC-CLUB-L_C0.5"):
                raw = [r["result"]["admitted"] for r in records if r["key"][0] == space and r["key"][3:5] == [a, alpha] and r["policy"] == p]
                cells.append(pm(raw))
            calibration_rows.append([name.split(" / ")[0], "Sine" if a == "sine" else f"${alpha:g}$", *cells])
    files["native_f1.tex"] = table("tab:u1000-native-f1", r"Native graph-edge F1 (\%, mean $\pm$ SE), distinct from component-pair F1.",
        "lrrrrr", [r"Space and method & Zipf $\alpha=0$ & $\alpha=0.5$ & $\alpha=1$ & $\alpha=1.5$ & Sine \\"], native_rows)
    files["certification.tex"] = table("tab:u1000-certified", r"Certified agents at $T=10^8$ (out of 1000, mean $\pm$ SE). The final LC graphs contain no false pair in any of the 75 setting/seed cases.",
        "llrr", [r"Space & Zipf $\alpha$ / Sine & LC-CLUB-U & LC-CLUB-L \\"], calibration_rows)
    pair_rows = []
    for space, name in zip(SPACES, NAMES):
        for a, alpha in ARRIVALS:
            target = curves[space, a, alpha, "LC-CLUB-L_C0.5"][:, -1]
            cells = []
            for p in ("LinUCB", "CLUB", "SCLUB"):
                delta = target - curves[space, a, alpha, p][:, -1]
                cells.append(pm(delta, 1e3) + f" ({int((delta < 0).sum())}/5)")
            pair_rows.append([name.split(" / ")[0], "Sine" if a == "sine" else f"${alpha:g}$", *cells])
    files["paired.tex"] = table("tab:u1000-paired", r"Seed-paired final regret differences: LC-CLUB-L minus the named method ($\times10^3$, mean $\pm$ SE). Parentheses count seeds with lower LC-CLUB-L regret; negative is favorable to LC-CLUB-L.",
        "llrrr", [r"Space & Zipf $\alpha$ / Sine & LinUCB & CLUB & SCLUB \\"], pair_rows)
    return files


def main_plot(rounds, curves, *, two_rows=False):
    """Compare one-row and two-row layouts using identical data and units."""
    scale = 1e6
    fig = plt.figure(figsize=(5.5, 3.60 if two_rows else 1.60))
    if two_rows:
        groups = fig.add_gridspec(2, 1, left=.12, right=.99,
                                 bottom=.14, top=.79, hspace=.88)
    else:
        groups = fig.add_gridspec(1, 2, wspace=.14, left=.105, right=.99,
                                 top=.78, bottom=.34)
    handles = None
    for j, space in enumerate(MAIN_SPACES):
        cell = groups[j, 0] if two_rows else groups[0, j]
        group = cell.subgridspec(1, 3, wspace=.17 if two_rows else .12)
        upper = max((curves[space, a, alpha, p]/scale).mean(axis=0).max()
                    for a, alpha in MAIN_ARRIVALS for p in CUMULATIVE_POLICIES)
        shared = None
        for i, (a, alpha) in enumerate(MAIN_ARRIVALS):
            ax = fig.add_subplot(group[0, i], sharey=shared)
            if shared is None:
                shared = ax
            for p in CUMULATIVE_POLICIES:
                x = curves[space, a, alpha, p]/scale
                mean = x.mean(axis=0)
                se = x.std(axis=0, ddof=1)/np.sqrt(x.shape[0])
                # +/- one standard error across the five seeds; drawn even where thinner than the line.
                ax.fill_between(rounds/1e6, mean-se, mean+se, color=COLORS[p], alpha=.3, linewidth=0)
                line, = ax.plot(rounds/1e6, mean, color=COLORS[p], ls=STYLES[p],
                                lw=1.05 if two_rows else .9, label=LABELS[p])
                np.testing.assert_array_equal(line.get_xdata(), rounds/1e6)
                np.testing.assert_array_equal(line.get_ydata(), mean)
            assert len(ax.lines) == 4 and len(ax.collections) == 4
            ax.set_xlim(0, 100); ax.set_ylim(0, upper*1.08)
            ax.set_xticks([0, 50, 100] if two_rows else [0, 100])
            ax.yaxis.set_major_locator(MaxNLocator(2, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(labelsize=7.5 if two_rows else 7,
                           pad=2, length=2.2, width=.55,
                           labelleft=i == 0)
            ax.get_xticklabels()[0].set_ha("left")
            ax.get_xticklabels()[-1].set_ha("right")
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#777777")
                ax.spines[side].set_linewidth(.55)
            ax.grid(axis="y", color="#e5e5e5", linewidth=.45)
            ax.set_axisbelow(True)
            ax.set_title(rf"$\alpha={alpha:g}$" if a == "zipf" else "Sine",
                         fontsize=8 if two_rows else 8, pad=4)
            handles = ax.get_legend_handles_labels()
        bounds = cell.get_position(fig)
        fig.text(bounds.x0 if two_rows else (bounds.x0+bounds.x1)/2,
                 bounds.y1 + .105 if two_rows else .93,
                 f"({chr(97+j)}) " + NAMES[j].split(" / ")[0],
                 ha="left" if two_rows else "center", va="center",
                 fontsize=8.8 if two_rows else 8.5, fontweight="medium")
    fig.supylabel(r"Cumulative regret ($\times 10^6$)",
                  x=.025 if two_rows else .020,
                  y=.475 if two_rows else .56, fontsize=8 if two_rows else 7.8)
    fig.supxlabel("Rounds (millions)", y=.045 if two_rows else .165,
                  fontsize=8 if two_rows else 7.8)
    fig.legend(*handles, loc="upper center" if two_rows else "lower center",
               bbox_to_anchor=(.54, 1.0) if two_rows else (.54, .01),
               ncol=4, fontsize=7.8 if two_rows else 7.8, frameon=False,
               columnspacing=1.3, handlelength=2.2, handletextpad=.5)
    artifacts = []
    stem = f"{STEM}_main_two_rows" if two_rows else f"{STEM}_main"
    for suffix in ("pdf", "png"):
        path = FIGURES / f"{stem}.{suffix}"
        # Crop the outer white margin so the figure fills the text width.
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.02)
        artifacts.append(path)
    plt.close(fig)
    return artifacts


def plots(rounds, curves):
    # Times-style text and math to match the manuscript body.
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text"],
        "mathtext.fontset": "stix", "font.size": 8., "axes.titlesize": 8.5,
        "axes.labelsize": 8., "xtick.labelsize": 7., "ytick.labelsize": 7., "pdf.fonttype": 42})
    artifacts = []
    for slug, arrivals in [("main", MAIN_ARRIVALS)] + ([] if MAIN_ONLY else [
            ("zipf" + str(alpha).replace(".", "p"), [(a, alpha)]) for a, alpha in ARRIVALS if a == "zipf"] + [("sine", [("sine", None)])]):
        is_main = slug == "main"
        if is_main:
            artifacts.extend(main_plot(rounds, curves))
            artifacts.extend(main_plot(rounds, curves, two_rows=True))
            continue
        spaces = MAIN_SPACES if is_main else SPACES
        fig = plt.figure(figsize=(7.0, 4.3) if is_main else (7.0, 1.90))
        grid = fig.add_gridspec(len(spaces) if is_main else len(arrivals),
                              len(arrivals) if is_main else len(spaces),
                              hspace=.48 if is_main else .50, wspace=.32 if is_main else .34,
                              left=.10 if is_main else .075, right=.98,
                              top=.90 if is_main else .86, bottom=.22 if is_main else .30)
        handles = None
        for i, (a, alpha) in enumerate(arrivals):
            for j, space in enumerate(spaces):
                name = NAMES[SPACES.index(space)]
                ax = fig.add_subplot(grid[j, i] if is_main else grid[i, j])
                for p in CUMULATIVE_POLICIES:
                    x = curves[space, a, alpha, p] / 1000
                    mean, se = x.mean(axis=0), x.std(axis=0, ddof=1)/np.sqrt(5)
                    line, = ax.plot(rounds/1e6, mean, color=COLORS[p], ls=STYLES[p], lw=1.35 if is_main else 1.0, label=LABELS[p])
                    ax.fill_between(rounds/1e6, mean-se, mean+se, color=COLORS[p], alpha=.16, linewidth=0)
                    np.testing.assert_array_equal(line.get_xdata(), rounds/1e6)
                    np.testing.assert_array_equal(line.get_ydata(), mean)
                assert len(ax.lines) == 4
                ax.set_xlim(0, 100); ax.set_ylim(0, None)
                if is_main:
                    upper = max((curves[space, aa, al, p]/1000).mean(axis=0).max()
                                for aa, al in MAIN_ARRIVALS for p in CUMULATIVE_POLICIES)
                    ax.set_ylim(0, upper*1.08)
                ax.grid(alpha=.16, linewidth=.4); ax.yaxis.set_major_locator(MaxNLocator(3))
                ax.set_xticks([0, 50, 100]); ax.tick_params(pad=1, length=2)
                if is_main:
                    arrival_title = rf"$\alpha={alpha:g}$" if a == "zipf" else "Sine"
                    ax.set_title(name.split(" / ")[0] + " | " + arrival_title,
                                 pad=7, fontsize=10)
                    ax.tick_params(labelsize=9, pad=3, length=3)
                else:
                    ax.set_title(name.split(" / ")[0] + (f" | Zipf {alpha:g}" if a == "zipf" else " | Sine"), pad=4)
                    ax.set_xlabel("Rounds (millions)", labelpad=1)
                if j == 0 and not is_main:
                    ax.set_ylabel(CUMULATIVE_YLABEL, labelpad=1)
                handles = ax.get_legend_handles_labels()
        if is_main:
            fig.supylabel(CUMULATIVE_YLABEL, x=.015, fontsize=10, y=.56)
            fig.supxlabel("Rounds (millions)", y=.105, fontsize=10)
        fig.legend(*handles, loc="lower center", ncol=4, fontsize=10 if is_main else 7, frameon=False,
                   columnspacing=1.1, handlelength=2.1, borderaxespad=.2)
        for suffix in ("pdf", "png"):
            path = FIGURES / f"{STEM}_{slug}.{suffix}"
            fig.savefig(path, dpi=200)
            artifacts.append(path)
        plt.close(fig)
    return artifacts


def main():
    global EVIDENCE, TABLES, FIGURES, STEM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--stem", default=STEM)
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--extensions", type=Path, help="Folder with pairwise/ and phase/ main cases")
    args = parser.parse_args()
    EVIDENCE, TABLES, FIGURES, STEM = args.evidence, args.tables, args.figures, args.stem
    global MAIN_ONLY
    MAIN_ONLY = args.main_only
    _, rounds, curves, records, structures = inputs()
    files = render_tables(rounds, curves, records, structures, args.extensions)
    if args.check:
        for name, text in files.items():
            assert (TABLES / name).read_text() == text, name
        print(f"All {len(files)} generated tables match unrounded five-seed evidence.")
        return
    TABLES.mkdir(exist_ok=True)
    for name, text in files.items():
        (TABLES / name).write_text(text)
    artifacts = [*(TABLES / name for name in files), *plots(rounds, curves)]
    (EVIDENCE / "render_manifest.json").write_text(json.dumps(dict(
        generator_sha256=digest(__file__), input_sha256={n: digest(EVIDENCE/n) for n in
            ("curves.npz", "records.json", "structure_by_seed.csv", "report.json")},
        outputs={str(p.resolve()): digest(p) for p in artifacts}), indent=2) + "\n")
    print(f"Wrote {len(files)} tables and {len(artifacts)-len(files)} figure files.")


if __name__ == "__main__":
    main()
