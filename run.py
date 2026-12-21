import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile


for variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ["MPLBACKEND"] = "Agg"

ROOT = Path(__file__).resolve().parent


def smoke_config(config, sharing=False):
    
    config = deepcopy(config)
    config.update(rounds=10_000, seeds=[10], workers=1)
    if sharing:
        config.update(rounds=20_000, users=20, reward_model='gaussian', reward_sd=0.,
                      arrival={'model': 'balanced_shuffle'})
        config['certification']['coefficients'] = [0.5]
        for key in ('selected_policy_ids', 'policy_groups'):
            config.pop(key, None)
    return config


def main():
    parser = argparse.ArgumentParser(description='Run a paper configuration or a short installation check on the CPU.')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--config", type=Path, help="JSON configuration to run")
    selection.add_argument("--all", action="store_true", help="run all 15 paper settings")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--smoke", action="store_true",
                        help="use seed 10 and 10,000 rounds; installation check only")
    checks.add_argument("--smoke-sharing", action="store_true",
                        help="test-only 20,000 rounds, 20 users, balanced arrivals and noiseless rewards")
    args = parser.parse_args()
    paths = sorted((ROOT / "configs").glob("*.json")) if args.all else [args.config]
    if args.out.exists():
        parser.error("output directory already exists; choose a new directory")

    from lcclub.runner import run
    from lcclub.audit_recording import audit_run

    for path in paths:
        config = json.loads(path.read_text())
        if args.smoke or args.smoke_sharing:
            config = smoke_config(config, sharing=args.smoke_sharing)
        mode = 'smoke-sharing' if args.smoke_sharing else 'smoke' if args.smoke else 'paper'
        output = args.out / path.stem if args.all else args.out
        print(f"{path.stem}: {config['rounds']:,} rounds, seeds {config['seeds']}", flush=True)
        with tempfile.TemporaryDirectory(prefix="lcclub-config-") as temporary:
            effective = Path(temporary) / "config.json"
            effective.write_text(json.dumps(config, indent=2) + "\n")
            run(effective, output, mode)
        audits = audit_run(output)
        if not audits:
            raise RuntimeError("no completed recorded cases were found")
        if args.smoke_sharing:
            summary = json.loads((output / 'completion.json').read_text())
            for case in summary['cases']:
                for row in case['results']:
                    if row['method'] in ('LC-CLUB-U', 'LC-CLUB-L'):
                        if row['admitted'] == 0 or row['edge_count'] == 0:
                            raise RuntimeError('sharing smoke did not exercise admission and direct edges')
        (output / "audit.json").write_text(json.dumps(audits, indent=2) + "\n")
        print(f"Audited {len(audits)} case(s): {output}", flush=True)


if __name__ == "__main__":
    main()
