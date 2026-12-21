# Running the paper experiments

Run commands from the repository root. Each campaign has a generator in `campaigns/`, which writes one configuration per task to
`campaigns/configs/<campaign>/` and the task list to `campaigns/tasks/<campaign>.json`. The
generated files are included; `tests/test_campaigns.py` checks that the generators reproduce them
exactly. All tasks use T = 10^8 rounds and seeds 10-14.

| Campaign | Tasks | Content |
|---|---:|---|
| `main` | 525 | 3 arm spaces x 5 arrival settings x 5 seeds x 7 methods |
| `perturbed` | 60 | Gaussian-perturbed contexts, 3 arrival settings x 5 seeds x 4 methods |
| `pllm` | 120 | PersonalLLM task, exact personas with u = 1000 and 200, 3 arrival settings x 5 seeds x 4 methods (needs `data/pllm_catalog.npz`) |

## Run

```bash
python campaigns/run_task.py --config campaigns/configs/main/unit_sphere-zipf_0-seed10-LinUCB.json \
    --out results/main/unit_sphere-zipf_0-seed10-LinUCB
```

`--out` must be `RESULTS/<task_id>` for the collectors. Add `--rounds 300000` for a quick run. To
run a whole campaign on one machine, for example,

```bash
python -c "import json; [print(t['task_id'], t['config']) for t in json.load(open('campaigns/tasks/main.json'))['tasks']]" |
    xargs -P 8 -n 2 sh -c 'python campaigns/run_task.py --config "$1" --out "results/main/$0"'
```

Each task directory contains the manifest, the sampled regret curve, compact state snapshots,
input-stream hashes and a recording audit.

About half of a LinUCB task is spent generating and hashing the input streams, which all methods of
a (setting, seed) share. `run_group.py` runs such tasks in one process, so the streams are generated
once. The outputs match separate runs and `RESULTS/<task_id>` gets the same
layout. `--plan` groups a campaign, optionally splitting groups whose estimated CPU time exceeds
`--max-hours`; `run_queue.py` runs a plan, skips groups already completed, and leaves partial ones
for inspection.

```bash
python campaigns/run_group.py --tasks campaigns/tasks/main.json --plan --max-hours 3 --out plan_main.json
python campaigns/run_queue.py --plan plan_main.json --results results/main --workers 8
```

`--launcher` prefixes every group command, for example with a cluster scheduler's job-step command.

## Collect

```bash
python analysis/collect_main.py   --tasks campaigns/tasks/main.json      --results results/main      --out outputs/evidence/main
python analysis/collect_groups.py --tasks campaigns/tasks/perturbed.json --results results/perturbed --out outputs/evidence/perturbed
python analysis/collect_groups.py --tasks campaigns/tasks/pllm.json      --results results/pllm      --out outputs/evidence/pllm
```

The collectors read completed tasks only and stop on any incomplete recording or unpaired input.
The renderers of the campaigns expect the full horizon of 10^8 rounds and five seeds.

## Render

```bash
python analysis/render_all.py --evidence outputs/evidence --out outputs
```

This writes the LaTeX tables to `outputs/tables/`, the figures to `outputs/figures/`, and the
numbers quoted in the text to `numbers.json` and `headline_numbers.json` in the evidence
directories. Steps without collected measurements are skipped. See the [extension commands](../extensions/README.md) for the additional algorithms and sensitivity experiments.
