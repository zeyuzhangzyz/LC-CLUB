import argparse
import csv
import json
from pathlib import Path
import platform
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lcclub.recording import load_regret_curve
from lcclub.runner import code_files, sha

ROOT = Path(__file__).resolve().parent
DISPLAY = ['LinUCB', 'CLUB', 'SCLUB', 'LC-CLUB-L']
LABELS = {'LinUCB': 'Independent', 'Oracle': 'Label-informed'}
COLORS = ['#8c564b', '#0072b2', '#e69f00', '#d62728']
STYLES = ['--', '-', '-.', '-']


def method_name(policy):
    base = policy.split('_C')[0]
    return LABELS.get(base, base)


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_se(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None


def summarize(directory, input_hashes=None):
    directory = Path(directory).resolve()

    def read_json(path):
        if input_hashes is not None:
            input_hashes[path] = sha(path)
        return json.loads(path.read_text())

    manifest = read_json(directory / 'manifest.json')
    config = manifest['config']
    completion = read_json(directory / 'completion.json')
    if completion['status'] != 'complete':
        raise ValueError(f'incomplete run: {directory}')
    expected = {(alpha, seed) for alpha in config['alphas'] for seed in config['seeds']}
    if (not expected or len(completion['cases']) != len(expected)
            or {(case['alpha'], case['seed']) for case in completion['cases']} != expected):
        raise ValueError(f'incomplete case matrix or duplicate cases: {directory}')
    policies = ([s['policy_id'] for s in manifest['effective_policies']]
                if 'effective_policies' in manifest else config.get('selected_policy_ids'))
    if policies is not None and (not policies or len(set(policies)) != len(policies)):
        raise ValueError(f'invalid policy selection: {directory}')
    if ('selected_policy_ids' in config and policies is not None
            and set(policies) != set(config['selected_policy_ids'])):
        raise ValueError(f'configuration/manifest policy mismatch: {directory}')
    rows, summaries, plots = [], [], []
    law = config.get('arrival', {}).get('model', 'zipf')
    for alpha in config['alphas']:
        setting = config['arm_space'] + (f'_zipf_{alpha:g}' if law == 'zipf' else f'_{law}')
        curves, rounds = {}, None
        for seed in sorted(config['seeds']):
            case = directory / f'alpha_{alpha:g}' / f'seed_{seed}'
            meta = read_json(case / 'recording.json')
            if meta['status'] != 'complete' or meta['valid_through_round'] != config['rounds']:
                raise ValueError(f'incomplete recording: {case}')
            if policies is None:
                policies = list(meta['policies'])
            result_rows = read_json(case / 'results.json')
            final = {row['policy_id']: row['regret'] for row in result_rows}
            if (not policies or set(meta['policies']) != set(policies)
                    or set(final) != set(policies) or len(result_rows) != len(policies)):
                raise ValueError(f'inconsistent recorded policy set: {case}')
            if input_hashes is not None and 'regret_rounds_path' in meta:
                path = case / meta['regret_rounds_path']
                input_hashes[path] = sha(path)
            for policy in policies:
                if input_hashes is not None:
                    path = case / meta['policies'][policy]['regret_path']
                    input_hashes[path] = sha(path)
                times, values = load_regret_curve(case, policy)
                if rounds is None:
                    rounds = np.array(times)
                if (len(times) == 0 or not np.array_equal(rounds, times)
                        or len(values) != len(times) or not np.isfinite(values).all()
                        or times[-1] != config['rounds'] or values[-1] != final[policy]):
                    raise ValueError(f'inconsistent regret recording: {case}, {policy}')
                curves.setdefault(policy, []).append(np.array(values))
                rows.append(dict(setting=setting, policy_id=policy, method=method_name(policy), seed=seed,
                                 rounds=int(times[-1]), final_regret=float(values[-1])))
        endpoint = int(rounds[-1]) - 1_000_000
        window = np.flatnonzero(rounds == endpoint) if endpoint >= 0 else []
        for policy in policies:
            values = np.stack(curves[policy])
            final_mean, final_se = mean_se(values[:, -1])
            delta_mean, delta_se = mean_se(values[:, -1] - values[:, window[0]]) if len(window) else (None, None)
            summaries.append(dict(setting=setting, policy_id=policy, method=method_name(policy), seeds=len(values),
                                  rounds=int(rounds[-1]), final_regret_mean=final_mean, final_regret_se=final_se,
                                  last_1m_increment_mean=delta_mean, last_1m_increment_se=delta_se))
        plots.append((setting, rounds, curves))
    return rows, summaries, plots


def main():
    parser = argparse.ArgumentParser(description='Summarize and plot freshly generated simulation outputs.')
    parser.add_argument('--runs', type=Path, required=True, help='one completed run or the --all output directory')
    parser.add_argument('--out', type=Path, required=True, help='new directory for CSV tables and figures')
    args = parser.parse_args()
    manifests = ([args.runs / 'manifest.json'] if (args.runs / 'manifest.json').is_file()
                 else sorted(args.runs.glob('*/manifest.json')))
    if not manifests:
        parser.error('no simulation manifests found; run run.py first')
    if args.out.exists():
        parser.error('output directory already exists')
    sources = {str(path.relative_to(ROOT)): sha(path) for path in code_files()}
    inputs = {}
    rows, summaries, plots = [], [], []
    for manifest in manifests:
        a, b, c = summarize(manifest.parent, inputs)
        rows.extend(a); summaries.extend(b); plots.extend(c)
    if len({setting for setting, _, _ in plots}) != len(plots):
        parser.error('duplicate settings; provide one run per setting')
    args.out.mkdir(parents=True)
    write_csv(args.out / 'per_seed.csv', rows)
    write_csv(args.out / 'summary.csv', summaries)
    figures = 0
    for setting, rounds, curves in plots:
        selected = [p for family in DISPLAY for p in curves if p.split('_C')[0] == family]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for policy in selected:
            family = policy.split('_C')[0]
            index = DISPLAY.index(family)
            values = np.stack(curves[policy])
            mean = values.mean(axis=0)
            label = method_name(policy)
            variants = [p for p in selected if p.split('_C')[0] == family]
            style = STYLES[index] if len(variants) == 1 else ['-', '--', '-.', ':'][variants.index(policy) % 4]
            if '_C' in policy:
                label += f" (C={policy.split('_C')[1]})"
            ax.plot(rounds, mean, label=label, color=COLORS[index], ls=style)
            if len(values) > 1:
                se = values.std(axis=0, ddof=1) / np.sqrt(len(values))
                ax.fill_between(rounds, mean-se, mean+se, color=COLORS[index], alpha=.15, linewidth=0)
        ax.set(xlim=(0, rounds[-1]), ylim=(0, None), xlabel='Rounds', ylabel='Cumulative pseudo-regret',
               title=setting.replace('_', ' '))
        ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
        for suffix in ('pdf', 'png'):
            fig.savefig(args.out / f'{setting}.{suffix}', dpi=180)
        plt.close(fig)
        figures += 1
    if any(sha(path) != digest for path, digest in inputs.items()):
        raise RuntimeError('simulation inputs changed during reporting')
    for name, digest in sources.items():
        if sha(ROOT / name) != digest:
            raise RuntimeError('report source changed during reporting')
        dest = args.out / 'source_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    provenance = dict(source_sha256=sources, input_root=str(args.runs.resolve()),
                      inputs_sha256={str(p.relative_to(args.runs.resolve())): h for p, h in inputs.items()},
                      python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__,
                      outputs_sha256={p.name: sha(p) for p in sorted(args.out.iterdir()) if p.is_file()})
    (args.out / 'report_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Wrote {len(summaries)} summary rows and {figures} figures to {args.out}.')


if __name__ == '__main__':
    main()
