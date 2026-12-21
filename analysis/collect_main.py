"""Collect single-policy task outputs into the evidence format used by the renderers.

Reads completed task directories only; never runs a policy. Each task directory is the
output of ``run_task.py`` for one (arm space, arrival, seed, method). Within every
(arm space, arrival, seed) case, all methods must report identical input-stream hashes,
initial environments and regret-recording rounds (seed pairing).

Usage:
    python analysis/collect_main.py --tasks campaigns/tasks/<campaign>.json --results RESULTS --out EVIDENCE_DIR
where RESULTS/<task_id> is the --out directory given to campaigns/run_task.py for each task.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

POLICIES = ["LinUCB", "Oracle", "CLUB", "SCLUB", "UniCLUB", "LC-CLUB-U_C0.5", "LC-CLUB-L_C0.5"]
F1_ROUNDS = sorted({100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 20_000_000, 40_000_000,
                    50_000_000, 60_000_000, 80_000_000, 100_000_000})
REWARD = {"unit_sphere": "gaussian", "constructed_h2a4b4": "bernoulli", "augmented_unit_sphere": "bernoulli"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    """SHA-256 of every Python file of the simulation package used for collection."""
    code = Path(__file__).resolve().parents[1] / "lcclub"
    return {str(p.relative_to(code.parent)): sha(p) for p in sorted(code.rglob("*.py"))}


def mean_se(values):
    values = np.asarray(values, dtype=float)
    se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return float(values.mean()), se


def unpack(packed, n):
    return np.unpackbits(packed, count=n * n, bitorder="little").reshape(n, n).astype(bool)


def pair_counts(edges, labels):
    i, j = np.triu_indices(len(labels), 1)
    predicted, truth = edges[i, j], labels[i] == labels[j]
    tp = int((predicted & truth).sum()); fp = int((predicted & ~truth).sum())
    return tp, fp, int(truth.sum()) - tp


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def arrival_key(task, config):
    if config.get("arrival", {}).get("model", "zipf") == "sine":
        return "sine", None
    return "zipf", float(config["alphas"][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policies", default=",".join(POLICIES),
                        help="comma-separated policies expected in every case (default: the seven paper methods)")
    args = parser.parse_args()
    policies = args.policies.split(",")
    root = args.results.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lcclub.recording import load_regret_curve

    tasks = json.loads(args.tasks.read_text())["tasks"]
    args.out.mkdir(parents=True, exist_ok=False)
    cases, records, structures, sources = {}, [], [], []
    for task in tasks:
        folder = root / task["task_id"]
        completion = json.loads((folder / "completion.json").read_text())
        if completion["status"] != "complete":
            raise ValueError(f"incomplete task {task['task_id']}")
        audit = json.loads((folder / "audit.json").read_text())
        config = json.loads((folder / "manifest.json").read_text())["config"]
        arrival, alpha = arrival_key(task, config)
        seed = int(config["seeds"][0])
        case_dir = next(folder.glob("alpha_*/seed_*"))
        meta = json.loads((case_dir / "recording.json").read_text())
        if meta["status"] != "complete" or meta["valid_through_round"] != config["rounds"]:
            raise ValueError(f"incomplete recording {task['task_id']}")
        (result,) = json.loads((case_dir / "results.json").read_text())
        policy = result["policy_id"]
        if policy != task["method"]:
            raise ValueError("policy mismatch")
        rounds, values = load_regret_curve(case_dir, policy)
        rounds, values = np.asarray(rounds), np.asarray(values, dtype=float)
        if rounds[-1] != config["rounds"] or values[-1] != result["regret"]:
            raise ValueError("final regret differs from the saved curve")
        (case_row,) = completion["cases"]
        with np.load(case_dir / "initial_environment.npz") as initial:
            labels = initial["cluster_ids"].copy()
            theta_digest = hashlib.sha256(np.ascontiguousarray(initial["theta"]).tobytes()).hexdigest()
        key = (config["arm_space"], arrival, alpha, seed)
        pairing = dict(stream=case_row["stream_sha256"], driver=case_row.get("paired_driver_sha256"),
                       theta=theta_digest, labels=hashlib.sha256(labels.tobytes()).hexdigest(),
                       rounds=hashlib.sha256(rounds.tobytes()).hexdigest())
        case = cases.setdefault(key, dict(pairing=pairing, policies={}))
        if case["pairing"] != pairing:
            raise ValueError(f"unpaired inputs in case {key}: {task['task_id']}")
        case["policies"][policy] = values
        info = meta["policies"][policy]
        kind = "ac" if policy.startswith("LC-") else "native"
        for t in F1_ROUNDS:
            if t > config["rounds"]:
                continue
            snapshot = case_dir / info["snapshot_pattern"].format(round=t)
            if not snapshot.exists():
                continue
            with np.load(snapshot) as state:
                graph = unpack(state["graph_bits"], len(labels)) if "graph_bits" in state.files else None
                groups = state["cluster_ids"].copy() if "cluster_ids" in state.files else None
            metrics = []
            if kind == "ac":
                metrics.append(("effective", "direct_certified_edges", graph))
            else:
                if groups is None:
                    raise ValueError(f"missing native groups {task['task_id']}")
                metrics.append(("effective", "effective_pool_pairs", groups[:, None] == groups[None, :]))
            if graph is not None:
                metrics.append(("raw_graph", "native_graph_edges", graph))
            for metric_type, semantics, edges in metrics:
                tp, fp, fn = pair_counts(edges, labels)
                structures.append(dict(arm_space=key[0], users=len(labels), arrival=arrival,
                    alpha="" if alpha is None else alpha, seed=seed, policy=policy, round=t,
                    metric_type=metric_type, semantics=semantics, tp=tp, fp=fp, fn=fn, f1=f1(tp, fp, fn),
                    snapshot=str(snapshot.relative_to(root)), snapshot_sha256=sha(snapshot)))
        records.append(dict(key=[key[0], REWARD[key[0]], int(config["users"]), arrival, alpha, seed],
                            policy=policy, result=result, case_path=str(case_dir.relative_to(root)),
                            wall_seconds=case_row.get("wall_seconds"),
                            policy_seconds=case_row.get("policy_seconds")))
        sources.append(dict(task=task["task_id"], manifest_sha256=sha(folder / "manifest.json"),
                            artifacts_sha256=sha(folder / "artifacts_sha256.json"), audit=audit))

    # Assemble five-seed setting arrays in a fixed policy order.
    settings = sorted({k[:3] for k in cases}, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2]))
    common_rounds = None
    arrays, summaries, windows, windows_1m, paired = {}, [], [], [], []
    for index, (space, arrival, alpha) in enumerate(settings):
        sid = f"setting{index:02d}"
        seeds = sorted(k[3] for k in cases if k[:3] == (space, arrival, alpha))
        for policy in policies:
            stack = np.stack([cases[(space, arrival, alpha, s)]["policies"][policy] for s in seeds])
            arrays[f"{sid}__{policy}"] = stack
            rows = [r for r in records if r["key"][0] == space and r["key"][3] == arrival
                    and r["key"][4] == alpha and r["policy"] == policy]
            m, se = mean_se(stack[:, -1])
            admitted = [r["result"].get("admitted") for r in rows]
            summaries.append(dict(setting_id=sid, arm_space=space, reward_model=REWARD[space], users=1000,
                arrival=arrival, alpha=alpha, policy=policy, seeds=seeds, regret_mean=m, regret_se=se,
                admitted_mean=mean_se(admitted)[0] if None not in admitted else None,
                admitted_se=mean_se(admitted)[1] if None not in admitted else None))
        for s in seeds:
            sample = next(r for r in records if r["key"][0] == space and r["key"][3] == arrival
                          and r["key"][4] == alpha and r["key"][5] == s)
            here = np.load(root / sample["case_path"] / "regret/rounds.npy")
            if common_rounds is None:
                common_rounds = here
            elif not np.array_equal(common_rounds, here):
                raise ValueError("regret rounds differ across cases")
        for width, sink in ((10_000_000, windows), (1_000_000, windows_1m)):
            stops = [t for t in range(width, int(common_rounds[-1]) + 1, width)]
            for policy in policies:
                stack = arrays[f"{sid}__{policy}"]
                for stop in stops:
                    a = int(np.flatnonzero(common_rounds == stop - width)[0]); b = int(np.flatnonzero(common_rounds == stop)[0])
                    m, se = mean_se(stack[:, b] - stack[:, a])
                    sink.append(dict(setting_id=sid, arm_space=space, reward_model=REWARD[space], users=1000,
                        arrival=arrival, alpha=alpha, policy=policy, seeds=seeds, start_round=stop - width,
                        stop_round=stop, increment_mean=m, increment_se=se, regret_per_round=m / width))
        if "LC-CLUB-L_C0.5" not in policies:
            continue
        target = arrays[f"{sid}__LC-CLUB-L_C0.5"][:, -1]
        for other in ("LinUCB", "CLUB", "SCLUB", "Oracle"):
            diff = target - arrays[f"{sid}__{other}"][:, -1]
            m, se = mean_se(diff)
            paired.append(dict(setting_id=sid, arm_space=space, reward_model=REWARD[space], users=1000,
                arrival=arrival, alpha=alpha, comparison=f"LC-CLUB-L minus {other}", seeds=seeds,
                differences=diff.tolist(), mean=m, se=se, lower_regret_seeds=int((diff < 0).sum())))
    np.savez_compressed(args.out / "curves.npz", rounds=common_rounds, **arrays)
    (args.out / "records.json").write_text(json.dumps(records, indent=1) + "\n")
    with (args.out / "structure_by_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(structures[0])); writer.writeheader(); writer.writerows(structures)
    report = dict(status="complete", trajectories=len(records), cases=len(cases), axes="linear", smoothing=False,
                  uncertainty="mean +/- one seed standard error; ddof=1", summaries=summaries,
                  paired_differences=paired, windows=windows, windows_1m=windows_1m, figures=[],
                  sources=sources, pairing={"|".join(map(str, k)): v["pairing"] for k, v in cases.items()},
                  numerical_source_sha256=source_hashes())
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(dict(trajectories=len(records), cases=len(cases), settings=len(settings),
                          structure_rows=len(structures))))


if __name__ == "__main__":
    main()
