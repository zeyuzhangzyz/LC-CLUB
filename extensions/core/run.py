"""Run a list of cases locally, one case per process.

    python -m extensions.core.run CASES.json OUTDIR [--workers N] [--indices 0,1,5]
                                  [--users U] [--rounds T]

Each case writes OUTDIR/<case id>.json; matching completed cases are skipped, so an interrupted
run can be restarted with the same command. --users and --rounds shrink every case for a quick
check (the numbers are then not those of the paper). Every process uses one numerical thread.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402


def _one(job):
    case, outdir = job
    from extensions.core.cases import completed_case, run_case, write_json
    output = Path(outdir) / f"{case['id']}.json"
    begin = time.perf_counter()
    try:
        if completed_case(output, case):
            return case["id"], "exists", 0.
        data = run_case(case)
    except Exception:  # report and continue with the other cases
        return case["id"], "failed\n" + traceback.format_exc(), time.perf_counter() - begin
    data["wall_seconds"] = time.perf_counter() - begin
    write_json(data, output)
    return case["id"], "done", data["wall_seconds"]


def run_cases(cases, outdir, workers=1):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(case, str(outdir)) for case in cases]
    failed = 0
    context = multiprocessing.get_context("spawn")
    with context.Pool(max(1, workers), maxtasksperchild=1) as pool:
        for name, status, seconds in pool.imap_unordered(_one, jobs):
            print(f"{status.splitlines()[0]:>7} {name} ({seconds:.1f} s)", flush=True)
            if status.startswith("failed"):
                failed += 1
                print(status, file=sys.stderr, flush=True)
    return failed


def main(argv=None):
    from extensions.core.cases import scale
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("cases", type=Path)
    cli.add_argument("outdir", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--indices", default="", help="comma-separated case indices (default: all)")
    cli.add_argument("--users", type=int, default=None)
    cli.add_argument("--rounds", type=int, default=None)
    args = cli.parse_args(argv)
    cases = json.loads(args.cases.read_text())
    if args.indices:
        cases = [cases[int(i)] for i in args.indices.split(",")]
    cases = [scale(c, args.users, args.rounds) for c in cases]
    failed = run_cases(cases, args.outdir, args.workers)
    if failed:
        sys.exit(f"{failed} case(s) failed")


if __name__ == "__main__":
    main()
