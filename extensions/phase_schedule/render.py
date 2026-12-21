"""Rows "Phase-LC-CLUB-L" of Tables 2, 3 and 25 from the outputs of extensions.core.run.

    python -m extensions.phase_schedule.render RESULTS [RESULTS ...] --out OUT

Writes OUT/main/main_rows.tex and OUT/pllm/pllm_rows.tex and prints the final phase of each run.
"""
import argparse
from collections import Counter
from pathlib import Path

from extensions.core.rows import render
from extensions.core.tables import rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    for results in args.results:
        render(results, args.out / results.name, "Phase-LC-CLUB-L")
        stages = Counter()
        for case, row, _ in rows(results):
            stages[case.get("pllm_group", case["space"]), case["arrival"], row.get("final_stage"),
                   round(row.get("final_stage_gamma") or 0, 4)] += 1
        for (space, arrival, stage, gamma), n in sorted(stages.items(), key=str):
            print(f"  {space} {arrival}: final phase {stage} (gap guess {gamma}) in {n} run(s)")


if __name__ == "__main__":
    main()
