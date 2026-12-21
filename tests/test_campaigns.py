"""The campaign generators reproduce the shipped task configurations exactly."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGNS = {'main': 525, 'perturbed': 60, 'pllm': 120}


PLLM_CATALOG = ROOT / 'data' / 'pllm_catalog.npz'


@pytest.mark.parametrize('campaign', sorted(CAMPAIGNS))
def test_generator_matches_shipped_configs(campaign, tmp_path):
    if campaign == 'pllm' and not PLLM_CATALOG.exists():
        pytest.skip('data/pllm_catalog.npz not built (see README)')
    env = dict(os.environ, LCCLUB_CAMPAIGN_DIR=str(tmp_path))
    subprocess.run([sys.executable, str(ROOT / 'campaigns' / f'{campaign}.py')], cwd=ROOT / 'campaigns',
                   env=env, check=True, capture_output=True)
    tasks = json.loads((tmp_path / 'tasks' / f'{campaign}.json').read_text())['tasks']
    shipped = json.loads((ROOT / 'campaigns' / 'tasks' / f'{campaign}.json').read_text())['tasks']
    assert len(tasks) == CAMPAIGNS[campaign] and tasks == shipped
    assert len({t['task_id'] for t in tasks}) == len(tasks)
    for task in tasks:
        new = tmp_path / 'configs' / campaign / f"{task['task_id']}.json"
        assert new.read_bytes() == (ROOT / task['config']).read_bytes(), task['task_id']


def test_task_configs_select_one_seed_and_method():
    for campaign in CAMPAIGNS:
        for task in json.loads((ROOT / 'campaigns' / 'tasks' / f'{campaign}.json').read_text())['tasks']:
            config = json.loads((ROOT / task['config']).read_text())
            assert config['seeds'] == [task['seed']] and config['selected_policy_ids'] == [task['method']]
            assert config['rounds'] == 100_000_000 and config['workers'] == 1
