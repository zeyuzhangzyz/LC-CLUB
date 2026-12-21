"""Collect a grouped campaign (perturbed or pllm) into an evidence directory.

Reads completed single-policy task directories only; never runs a policy. A case is
(group, arm space, arrival, seed); within every case all policies must report identical
input-stream, driver, preference-vector, label and recording-round hashes.

Usage:
    python analysis/collect_groups.py --tasks campaigns/tasks/<campaign>.json --results RESULTS --out EVIDENCE_DIR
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

F1_ROUNDS = [1_000_000, 10_000_000, 20_000_000, 40_000_000, 60_000_000, 80_000_000, 100_000_000]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    """SHA-256 of every Python file of the simulation package used for collection."""
    code = Path(__file__).resolve().parents[1] / "lcclub"
    return {str(p.relative_to(code.parent)): sha(p) for p in sorted(code.rglob("*.py"))}


def mean_se(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def unpack(packed, n):
    return np.unpackbits(packed, count=n * n, bitorder="little").reshape(n, n).astype(bool)


def pair_counts(edges, labels):
    i, j = np.triu_indices(len(labels), 1)
    predicted, truth = edges[i, j], labels[i] == labels[j]
    tp = int((predicted & truth).sum()); fp = int((predicted & ~truth).sum())
    return tp, fp, int(truth.sum()) - tp


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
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
        case_dir = next(folder.glob("alpha_*/seed_*"))
        meta = json.loads((case_dir / "recording.json").read_text())
        if meta["status"] != "complete" or meta["valid_through_round"] != config["rounds"]:
            raise ValueError(f"incomplete recording {task['task_id']}")
        (result,) = json.loads((case_dir / "results.json").read_text())
        policy = result["policy_id"]
        if policy != task["method"] or int(config["seeds"][0]) != task["seed"]:
            raise ValueError(f"task/result mismatch {task['task_id']}")
        rounds, values = load_regret_curve(case_dir, policy)
        rounds, values = np.asarray(rounds), np.asarray(values, dtype=float)
        if rounds[-1] != config["rounds"] or values[-1] != result["regret"]:
            raise ValueError("final regret differs from the saved curve")
        (case_row,) = completion["cases"]
        with np.load(case_dir / "initial_environment.npz") as initial:
            labels = initial["cluster_ids"].copy()
            theta_digest = hashlib.sha256(np.ascontiguousarray(initial["theta"]).tobytes()).hexdigest()
        key = (task["group"], task["space"], task["arrival"], task["seed"])
        pairing = dict(stream=case_row["stream_sha256"], driver=case_row.get("paired_driver_sha256"),
                       theta=theta_digest, labels=hashlib.sha256(labels.tobytes()).hexdigest(),
                       rounds=hashlib.sha256(rounds.tobytes()).hexdigest())
        case = cases.setdefault(key, dict(pairing=pairing, policies={}))
        if case["pairing"] != pairing:
            raise ValueError(f"unpaired inputs in case {key}: {task['task_id']}")
        case["policies"][policy] = values
        info = meta["policies"][policy]
        final = {}
        for t in sorted({r for r in F1_ROUNDS if r <= config["rounds"]} | {config["rounds"]}):
            snapshot = case_dir / info["snapshot_pattern"].format(round=t)
            if not snapshot.exists():
                continue
            with np.load(snapshot) as state:
                if "cluster_ids" not in state.files:          # LC and Phase variants store the graph
                    edges = unpack(state["graph_bits"], len(labels))
                else:
                    groups = state["cluster_ids"].copy()
                    edges = groups[:, None] == groups[None, :]
            tp, fp, fn = pair_counts(edges, labels)
            structures.append(dict(group=key[0], arm_space=key[1], arrival=key[2], seed=key[3], policy=policy,
                                   round=t, tp=tp, fp=fp, fn=fn, f1=f1(tp, fp, fn)))
            final = dict(tp=tp, fp=fp, fn=fn, f1=f1(tp, fp, fn), round=t)
        if final.get("round") != config["rounds"]:
            raise ValueError(f"missing final snapshot {task['task_id']}")
        records.append(dict(group=key[0], arm_space=key[1], arrival=key[2], seed=key[3], policy=policy,
                            result=result, final_pairs=final, case_path=str(case_dir.relative_to(root)),
                            wall_seconds=case_row.get("wall_seconds"), arrival_metadata=completion.get("arrival")))
        sources.append(dict(task=task["task_id"], manifest_sha256=sha(folder / "manifest.json"),
                            artifacts_sha256=sha(folder / "artifacts_sha256.json"), audit=audit))

    settings = sorted({k[:3] for k in cases})
    common_rounds, arrays, summaries = None, {}, []
    for index, (group, space, arrival) in enumerate(settings):
        sid = f"setting{index:02d}"
        seeds = sorted(k[3] for k in cases if k[:3] == (group, space, arrival))
        policies = sorted({p for k in cases if k[:3] == (group, space, arrival) for p in cases[k]["policies"]})
        for s in seeds:
            if set(cases[(group, space, arrival, s)]["policies"]) != set(policies):
                raise ValueError(f"policy sets differ across seeds in {group} {space} {arrival}")
            sample = next(r for r in records if (r["group"], r["arm_space"], r["arrival"], r["seed"]) ==
                          (group, space, arrival, s))
            here = np.load(root / sample["case_path"] / "regret/rounds.npy")
            if common_rounds is None:
                common_rounds = here
            elif not np.array_equal(common_rounds, here):
                raise ValueError("regret rounds differ across cases")
        last = int(np.flatnonzero(common_rounds == common_rounds[-1] - 1_000_000)[0])
        for policy in policies:
            stack = np.stack([cases[(group, space, arrival, s)]["policies"][policy] for s in seeds])
            arrays[f"{sid}__{policy}"] = stack
            rows = [r for r in records if (r["group"], r["arm_space"], r["arrival"], r["policy"]) ==
                    (group, space, arrival, policy)]
            rows.sort(key=lambda r: r["seed"])
            res = [r["result"] for r in rows]
            summaries.append(dict(
                setting_id=sid, group=group, arm_space=space, arrival=arrival, policy=policy, seeds=seeds,
                regret=mean_se(stack[:, -1]), last_1m=mean_se(stack[:, -1] - stack[:, last]),
                admitted=[r.get("admitted") for r in res], first_admission=[r.get("first_admission") for r in res],
                last_admission=[r.get("last_admission") for r in res],
                admission_own_count=res[0].get("admission_own_count"),
                final_pairs=[r["final_pairs"] for r in rows]))
    np.savez_compressed(args.out / "curves.npz", rounds=common_rounds, **arrays)
    (args.out / "records.json").write_text(json.dumps(records, indent=1) + "\n")
    with (args.out / "structure_by_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(structures[0])); writer.writeheader(); writer.writerows(structures)
    report = dict(status="complete", trajectories=len(records), cases=len(cases), settings=len(settings),
                  uncertainty="mean, one seed standard error (ddof=1)", summaries=summaries, sources=sources,
                  pairing={"|".join(map(str, k)): v["pairing"] for k, v in cases.items()},
                  numerical_source_sha256=source_hashes())
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(dict(trajectories=len(records), cases=len(cases), settings=len(settings))))


if __name__ == "__main__":
    main()
