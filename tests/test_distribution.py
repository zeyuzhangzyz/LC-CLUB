import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from lcclub.runner import prepare_output
from tests.test_empirical import empirical_config

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_snapshot_includes_reporting_and_validation(tmp_path):
    out, manifest = prepare_output(tmp_path / 'run', empirical_config(rounds=20), 'test')
    for name in ['reproduce.py', 'verify.py', 'tests/test_reporting.py']:
        assert name in manifest['source_sha256']
        assert (out / 'source_snapshot' / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize('optimized', [False, True])
def test_verifier_rejects_invalid_config(tmp_path, optimized):
    shutil.copyfile(ROOT / 'verify.py', tmp_path / 'verify.py')
    shutil.copytree(ROOT / 'configs', tmp_path / 'configs')
    path = tmp_path / 'configs/unit_sphere_sine.json'
    cfg = json.loads(path.read_text())
    cfg['users'] = 999
    path.write_text(json.dumps(cfg))
    result = subprocess.run([sys.executable, *(['-O'] if optimized else []), str(tmp_path / 'verify.py')],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert 'users' in result.stderr


@pytest.mark.parametrize('space', ['unit_sphere', 'constructed_h2a4b4', 'augmented_unit_sphere'])
def test_sharing_smoke_exercises_admission_and_direct_edges(space):
    import run
    from lcclub.environment import Source
    from lcclub.policies import Policy, policy_specs
    config = json.loads((ROOT / 'configs' / f'{space}_sine.json').read_text())
    before = json.dumps(config, sort_keys=True)
    small = run.smoke_config(config, sharing=True)
    assert json.dumps(config, sort_keys=True) == before
    source = Source(small, 0., 10)
    policies = [Policy(s, source) for s in policy_specs(small, source) if s['kind'] == 'ac']
    assert len(policies) == 2
    for start, batch in source.batches():
        for policy in policies:
            policy.step(batch, start)
    for policy in policies:
        metrics = policy.metrics()
        assert metrics['admitted'] > 0 and metrics['edge_count'] > 0
