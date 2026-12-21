"""Case lists for Phase-LC-CLUB-L (no gap input; zeta = 2, C = 1/2).

    python -m extensions.phase_schedule.cases OUTDIR

Writes OUTDIR/main.json (30 cases: the six main settings of Tables 2 and 3, seeds 10-14) and
OUTDIR/pllm.json (30 cases: the PersonalLLM groups of Table 25).
"""
import argparse
import json
from pathlib import Path

from extensions.core.rows import main_cases, pllm_cases

POLICY = dict(id="Phase-LC-CLUB-L_C0.5", family="Phase-LC-CLUB-L", coefficient=.5, phase_alpha=2)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("outdir", type=Path)
    args = cli.parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, cases in (("main", main_cases("phase", [POLICY])), ("pllm", pllm_cases("phase", [POLICY]))):
        (args.outdir / f"{name}.json").write_text(json.dumps(cases, indent=1) + "\n")
        print(f"{args.outdir / name}.json: {len(cases)} cases")


if __name__ == "__main__":
    main()
