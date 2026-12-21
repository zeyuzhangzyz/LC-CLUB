"""Case lists for LC-CLUB-L with pairwise provisional pools at the paper's constant C = 1/2.

    python -m extensions.pairwise_pools.cases OUTDIR [--reference]

Writes OUTDIR/main.json (30 cases: the six main settings of Tables 2 and 3, seeds 10-14) and
OUTDIR/pllm.json (30 cases: the PersonalLLM groups of Table 25). --reference adds LC-CLUB-L at
C = 1/2 to every case, on the same streams, for the paired reductions quoted in Appendix C.7.
"""
import argparse
import json
from pathlib import Path

from extensions.core.rows import main_cases, pllm_cases

POLICY = dict(id="LC-CLUB-L-PW_C0.5", family="LC-CLUB-L-PW", coefficient=.5)
REFERENCE = dict(id="LC-CLUB-L_C0.5", family="LC-CLUB-L", coefficient=.5)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("outdir", type=Path)
    cli.add_argument("--reference", action="store_true")
    args = cli.parse_args(argv)
    policies = [POLICY] + ([REFERENCE] if args.reference else [])
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, cases in (("main", main_cases("pw", policies)), ("pllm", pllm_cases("pw", policies))):
        (args.outdir / f"{name}.json").write_text(json.dumps(cases, indent=1) + "\n")
        print(f"{args.outdir / name}.json: {len(cases)} cases")


if __name__ == "__main__":
    main()
