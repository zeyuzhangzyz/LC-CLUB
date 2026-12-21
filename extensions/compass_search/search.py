"""Equal-budget tuning by compass search (Section 7.3 and Appendix C.11 of the paper).

Each method starts at the constants of its released code (CLUB 1; SCLUB (alpha_theta, alpha_p) =
(1, sqrt 2); UniCLUB, rule of its released code, deletion and exploration coefficients (1.75, 1.4))
or at C = 1/2 for the LC-CLUB variants, on the lattice start * 2^(k/4). An iteration evaluates the
coordinate neighbours of the current point (each constant multiplied, then divided, by the ratio r;
two neighbours for one constant, four for two), each on the validation seeds. If the best neighbour
lowers the mean final regret, the search moves there and keeps r; otherwise it shrinks r from 2 to
sqrt 2 to 2^(1/4), and stops when nothing improves at 2^(1/4) or after ten iterations. The best of
the first 5, 10 and 15 evaluated configurations (in evaluation order, the start first) are the
selections at those budgets.

    python -m extensions.compass_search.search run      RESULTS --arrival zipf_1 [--methods ...] [--workers N]
    python -m extensions.compass_search.search test     RESULTS [--workers N]
    python -m extensions.compass_search.search transfer RESULTS [--workers N]
    python -m extensions.compass_search.search show     RESULTS

`run` searches every (space, method) of one arrival law and writes RESULTS/<arrival>/; `test` runs the
selections on the test seeds; `transfer` runs the ten-configuration Zipf 1 selections at u = 1000,
T = 1e8. Quick checks: --users, --rounds, --max-iterations and --seeds shrink the protocol (run, test
and transfer must then be given the same values).
"""
import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

SPACES = ("unit_sphere", "constructed_h2a4b4")
VALIDATION, TEST, TRANSFER = (110, 111, 112), (210, 211, 212, 213, 214), (310, 311, 312, 313, 314)
TUNING, MAIN = dict(users=250, rounds=25_000_000), dict(users=1000, rounds=100_000_000)
STEPS = (4, 2, 1)                # exponents of 2^(1/4): ratios 2, sqrt 2, 2^(1/4)
MAX_ITERATIONS = 10
BUDGETS = (5, 10, 15)
START = {"CLUB": (1.,), "SCLUB": (1., 1.), "UniCLUB-R": (1., 1.), "LC-CLUB-U": (.5,), "LC-CLUB-L": (.5,),
         "LC-CLUB-L-PW": (.5,), "Phase-LC-CLUB-L": (.5,)}
DEFAULT_METHODS = ("UniCLUB-R", "LC-CLUB-U", "CLUB", "SCLUB", "LC-CLUB-L", "Phase-LC-CLUB-L")


def value(method, k):
    return tuple(round(s * 2 ** (e / 4), 6) for s, e in zip(START[method], k))


def candidate(method, v):
    """Policy of `method` at lattice value v (the SCLUB value is (alpha_theta, alpha_p / sqrt 2))."""
    name = method + "_" + "_".join(f"{x:.5g}" for x in v)
    if method == "CLUB":
        return dict(id=name, family="CLUB", alpha=v[0], test_unseen=1)
    if method == "SCLUB":
        return dict(id=name, family="SCLUB", alpha=v[0], alpha_p=v[1] * math.sqrt(2))
    if method == "UniCLUB-R":
        return dict(id=name, family="UniCLUB-R", deletion_factor=v[0], exploration_factor=v[1])
    if method == "Phase-LC-CLUB-L":
        return dict(id=name, family="Phase-LC-CLUB-L", coefficient=v[0], phase_alpha=2)
    return dict(id=name, family=method, coefficient=v[0])


def case(group, space, arrival, seed, option, dims):
    return dict(id=f"{group}-{space}-{arrival}-{seed}-{option['id']}", space=space, arrival=arrival, seed=seed,
                policies=[option], **dims)


class Protocol:
    def __init__(self, args):
        self.tuning = dict(users=args.users or TUNING["users"], rounds=args.rounds or TUNING["rounds"])
        self.main = dict(users=args.transfer_users or MAIN["users"], rounds=args.transfer_rounds or MAIN["rounds"])
        self.max_iterations = args.max_iterations
        self.seeds = args.seeds

    def settings(self):
        return dict(tuning=self.tuning, transfer=self.main, max_iterations=self.max_iterations,
                    validation_seeds=list(VALIDATION[:self.seeds]), test_seeds=list(TEST[:self.seeds]),
                    transfer_seeds=list(TRANSFER[:self.seeds]))


class Search:
    def __init__(self, folder, pool, protocol, space, method, arrival):
        self.folder, self.pool, self.protocol = folder, pool, protocol
        self.space, self.method, self.arrival = space, method, arrival
        self.cache, self.order, self.log = {}, [], []
        self.validation = VALIDATION[:protocol.seeds]

    def evaluate(self, points):
        from extensions.core.run import _one
        new = [k for k in points if k not in self.cache]
        jobs = {}
        for k in new:
            option = candidate(self.method, value(self.method, k))
            for seed in self.validation:
                c = case("val", self.space, self.arrival, seed, option, self.protocol.tuning)
                jobs[k, seed] = (c, self.pool.submit(_one, (c, str(self.folder / "val"))))
        for k in new:
            regrets, false_pairs = [], 0
            for seed in self.validation:
                c, future = jobs[k, seed]
                status = future.result()[1]
                if status.startswith("failed"):
                    raise RuntimeError(status)
                row = json.loads((self.folder / "val" / f"{c['id']}.json").read_text())["results"][0]
                regrets.append(row["regret"])
                false_pairs += row.get("edge_FP") or 0
            self.cache[k] = dict(mean=mean(regrets), false_pairs=false_pairs, seeds=regrets)
            self.order.append(k)

    def run(self):
        n = len(START[self.method])
        current, step = (0,) * n, 0
        self.evaluate([current])
        for iteration in range(1, self.protocol.max_iterations + 1):
            neighbours = [tuple(c + d * STEPS[step] * (i == j) for j, c in enumerate(current))
                          for i in range(n) for d in (1, -1)]
            self.evaluate(neighbours)
            best = min(neighbours, key=lambda k: self.cache[k]["mean"])
            moved = self.cache[best]["mean"] < self.cache[current]["mean"]
            self.log.append(dict(iteration=iteration, ratio=2 ** (STEPS[step] / 4), current=value(self.method, current),
                                 current_mean=self.cache[current]["mean"], moved=moved,
                                 neighbours=[dict(value=value(self.method, k), **self.cache[k]) for k in neighbours]))
            if moved:
                current = best
            elif step + 1 < len(STEPS):
                step += 1
            else:
                break
            self.save(current, False)
        self.save(current, True)

    def save(self, current, done):
        from extensions.core.cases import write_json
        budgets = {}
        for n in BUDGETS:
            first = self.order[:n]
            k = min(first, key=lambda p: self.cache[p]["mean"])
            budgets[str(n)] = dict(value=value(self.method, k), evaluated=len(first), **self.cache[k])
        data = dict(space=self.space, method=self.method, arrival=self.arrival, done=done,
                    selected=value(self.method, current), evaluations=len(self.cache), iterations=len(self.log),
                    budgets=budgets, trajectory=self.log, protocol=self.protocol.settings(),
                    order=[dict(value=value(self.method, k), **self.cache[k]) for k in self.order])
        write_json(data, self.folder / f"trajectory-{self.space}-{self.method}.json")
        print(self.arrival, self.space, self.method, "iteration", len(self.log), "at", value(self.method, current),
              f"{self.cache[current]['mean'] / 1e3:.2f}", "DONE" if done else "", flush=True)


def _pool(workers):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn"),
                               max_tasks_per_child=1)


def search(results, arrival, methods, protocol, workers):
    folder = Path(results) / arrival
    (folder / "val").mkdir(parents=True, exist_ok=True)
    with _pool(workers) as pool:
        searches = [Search(folder, pool, protocol, space, m, arrival) for space in SPACES for m in methods]
        with ThreadPoolExecutor(max_workers=len(searches)) as threads:
            jobs = [threads.submit(s.run) for s in searches]
            for job in jobs:
                job.result()


def trajectories(results, protocol=None, *, allow_partial=False):
    paths = sorted(Path(results).glob("*/trajectory-*.json"))
    if not paths:
        raise ValueError(f"No search trajectories in {results}. Run the search first.")
    for path in paths:
        data = json.loads(path.read_text())
        if not allow_partial and not data["done"]:
            raise ValueError(f"Search not finished: {path}")
        if protocol is not None and data.get("protocol") != protocol.settings():
            raise ValueError(f"Protocol mismatch in {path}. Use the same settings for run, test and transfer.")
        yield data


def selection(results, arrival, space, method, budget):
    path = Path(results) / arrival / f"trajectory-{space}-{method}.json"
    data = json.loads(path.read_text())
    if not data["done"]:
        raise ValueError(f"Search not finished: {path}")
    return tuple(data["budgets"][str(budget)]["value"])


def options_for(searches, arrival, space, budgets):
    """Test options of one (arrival, space): LinUCB, every method at its selections, and the pairwise
    pools at the selections of LC-CLUB-L (row "+ pairwise pools" of Table 4)."""
    options = {"LinUCB": dict(id="LinUCB", family="LinUCB")}
    for data in searches:
        if data["arrival"] != arrival or data["space"] != space:
            continue
        for n in budgets:
            v = tuple(data["budgets"][str(n)]["value"])
            option = candidate(data["method"], v)
            options[option["id"]] = option
            if data["method"] == "LC-CLUB-L":
                pw = candidate("LC-CLUB-L-PW", v)
                options[pw["id"]] = pw
    if len(options) == 1:
        raise ValueError(f"No search selections for {arrival}, {space}")
    return list(options.values())


def run_cases(cases, folder, workers):
    from extensions.core.run import run_cases as runner
    if runner(cases, folder, workers):
        raise SystemExit("some cases failed")


def test(results, protocol, workers):
    searches = list(trajectories(results, protocol))
    seeds = TEST[:protocol.seeds]
    cases = []
    for arrival in sorted({d["arrival"] for d in searches}):
        for space in SPACES:
            for option in options_for(searches, arrival, space, BUDGETS):
                cases += [case("test", space, arrival, seed, option, protocol.tuning) for seed in seeds]
    run_cases(cases, Path(results) / "test", workers)


def transfer(results, protocol, workers):
    searches = list(trajectories(results, protocol))
    seeds = TRANSFER[:protocol.seeds]
    cases = []
    for space in SPACES:
        for option in options_for(searches, "zipf_1", space, (10,)):
            cases += [case("transfer", space, "zipf_1", seed, option, protocol.main) for seed in seeds]
    run_cases(cases, Path(results) / "transfer", workers)


def show(results):
    for d in trajectories(results, allow_partial=True):
        print(f"\n{d['arrival']} {d['space']} {d['method']}: {'done' if d['done'] else 'running'}, "
              f"end {d['selected']} {d['order'][0]['mean'] / 1e3:.2f} -> ..., {d['evaluations']} configurations")
        for t in d["trajectory"]:
            print(f"  it {t['iteration']:2d} ratio {t['ratio']:.3f} at {t['current']} {t['current_mean'] / 1e3:8.2f} | "
                  + "; ".join(f"{n['value']} {n['mean'] / 1e3:.2f}" for n in t["neighbours"])
                  + (" -> move" if t["moved"] else " -> shrink"))
        for n, b in d["budgets"].items():
            print(f"  best of first {n}: {b['value']} {b['mean'] / 1e3:.2f} (false pairs {b['false_pairs']})")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=("run", "test", "transfer", "show"))
    cli.add_argument("results", type=Path)
    cli.add_argument("--arrival", default="zipf_1", choices=("zipf_0", "zipf_1"))
    cli.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                     help="comma-separated, from " + ", ".join(START))
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--users", type=int, default=None, help="validation/test users (default 250)")
    cli.add_argument("--rounds", type=int, default=None, help="validation/test horizon (default 25M)")
    cli.add_argument("--transfer-users", type=int, default=None, help="default 1000")
    cli.add_argument("--transfer-rounds", type=int, default=None, help="default 1e8")
    cli.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    cli.add_argument("--seeds", type=int, default=None, help="use only the first SEEDS seeds of each set")
    args = cli.parse_args(argv)
    for name in ("users", "rounds", "transfer_users", "transfer_rounds", "workers", "max_iterations", "seeds"):
        value = getattr(args, name)
        if value is not None and value < 1:
            cli.error(f"--{name.replace('_', '-')} must be positive")
    protocol = Protocol(args)
    if args.command == "run":
        methods = list(dict.fromkeys(args.methods.split(",")))
        unknown = set(methods) - set(START)
        if unknown:
            cli.error(f"unknown methods {sorted(unknown)}")
        search(args.results, args.arrival, methods, protocol, args.workers)
    elif args.command == "test":
        test(args.results, protocol, args.workers)
    elif args.command == "transfer":
        transfer(args.results, protocol, args.workers)
    else:
        show(args.results)


if __name__ == "__main__":
    main()
