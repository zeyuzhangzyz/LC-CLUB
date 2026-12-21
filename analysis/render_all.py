"""Render every table, figure and quoted number of the campaigns from collected evidence.

Expects the collectors' outputs under EVIDENCE/<campaign> (main, perturbed, pllm) and writes
OUT/tables/*.tex and OUT/figures/*.{pdf,png}. Steps whose evidence is missing are skipped. The tables of the experiments in extensions/ are rendered by the
render module of each extension.

Usage: python analysis/render_all.py [--evidence outputs/evidence] [--out outputs]
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def steps(ev, tables, figures):
    """(script, evidence directories it reads, arguments)."""
    return [
        ("render_arxiv_campaign.py", ["main"],
         ["--evidence", str(ev / "main"), "--tables", str(tables), "--figures", str(figures)]),
        ("render_arxiv_f1_over_time.py", ["main"], ["--evidence", str(ev / "main"),
                                                    "--out", str(tables / "lc_f1_over_time.tex")]),
        ("arxiv_headline_numbers.py", ["main"], ["--evidence", str(ev / "main")]),
        ("render_arxiv_perturbed.py", ["perturbed"], ["--evidence", str(ev / "perturbed"), "--tables", str(tables)]),
        ("render_arxiv_pllm.py", ["pllm"], ["--evidence", str(ev / "pllm"), "--tables", str(tables)]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--evidence", type=Path, default=ROOT / "outputs" / "evidence")
    source.add_argument("--reference", action="store_true",
                        help="Render the bundled main and phase records without running a simulation.")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    evidence, tables, figures = args.evidence.resolve(), (args.out / "tables").resolve(), (args.out / "figures").resolve()
    if args.reference:
        # Renderers write their manifests beside the inputs. Keep archived inputs read-only.
        reference = ROOT / "reference"
        evidence = args.out.resolve() / "reference_inputs"
        shutil.copytree(reference / "main", evidence / "main", dirs_exist_ok=True)
    for path in (tables, figures):
        path.mkdir(parents=True, exist_ok=True)
    for script, needs, arguments in steps(evidence, tables, figures):
        if args.reference and "main" not in needs:
            continue
        missing = [n for n in needs if not (evidence / n / "report.json").exists()]
        if missing:
            print(f"skip {script}: missing evidence {', '.join(missing)}")
            continue
        if args.reference and script == "render_arxiv_campaign.py":
            arguments.extend(["--extensions", str(reference)])
        print(f"run {script}")
        subprocess.run([sys.executable, str(ROOT / "analysis" / script), *arguments], check=True, cwd=ROOT / "analysis")

    if args.reference:
        subprocess.run([sys.executable, "-m", "extensions.compass_search.render",
                        str(reference / "tuning.csv"), str(tables)], check=True, cwd=ROOT)
        subprocess.run([sys.executable, "-m", "extensions.compass_search.phase_path",
                        str(reference / "transfer"), str(tables)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
