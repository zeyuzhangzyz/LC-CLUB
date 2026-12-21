import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from lcclub.environment import Source
from lcclub.recording import CaseRecorder
from tests.test_empirical import empirical_config

ROOT = Path(__file__).resolve().parents[1]
SPACES = ('unit_sphere', 'constructed_h2a4b4', 'augmented_unit_sphere')


def config(space='unit_sphere', law='zipf'):
    cfg = json.loads((ROOT / 'configs' / f'{space}_sine.json').read_text())
    cfg.update(rounds=2000, theta_protocol='b4_orthogonal')
    cfg['arrival'] = ({'model': 'sine', 'amplitude': 1., 'period_rounds': 10_000}
                      if law == 'sine' else {'model': law})
    return cfg


@pytest.mark.parametrize('space', SPACES)
def test_seed_changes_only_b4_orientation_and_preserves_all_distances(space):
    cfg = config(space)
    before = json.dumps(cfg, sort_keys=True)
    base = np.asarray(cfg['preference_centers'])
    reference_distances = np.linalg.norm(base[:, None] - base[None, :], axis=-1)
    sources = [Source(cfg, .5, seed, generate_users=False) for seed in range(10, 15)]
    for source in sources:
        centers = source.theta[::100]
        assert not np.array_equal(centers[:, 6:], base[:, 6:])
        np.testing.assert_array_equal(centers[:, :6], base[:, :6])
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), np.linalg.norm(base, axis=1),
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(centers[:, None] - centers[None, :], axis=-1),
                                   reference_distances, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(source.theta, centers[source.labels])
        assert source.gamma == cfg['gap']
    assert len({s.theta.tobytes() for s in sources}) == 5
    assert json.dumps(cfg, sort_keys=True) == before


@pytest.mark.parametrize('law', ['zipf', 'sine'])
def test_rotation_keeps_other_streams_and_replay_prefixes_unchanged(law):
    cfg = config(law=law)
    source = Source(cfg, .5, 10)
    fixed = Source(dict(cfg, theta_protocol='fixed'), .5, 10)
    longer = Source(dict(cfg, rounds=3000), .5, 10)
    other_seed = Source(cfg, .5, 11)
    assert not np.array_equal(source.theta, fixed.theta)
    assert not np.array_equal(source.users, other_seed.users)
    np.testing.assert_array_equal(source.theta, longer.theta)
    np.testing.assert_array_equal(source.users, longer.users[:cfg['rounds']])
    for (_, rotated), (_, unrotated), (_, replay) in zip(
            source.batches(), fixed.batches(), longer.batches()):
        for field in (0, 2, 3, 4):
            np.testing.assert_array_equal(rotated[field], unrotated[field])
        assert not np.array_equal(rotated[1], unrotated[1])
        for a, b in zip(rotated, replay):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(fixed.theta, np.asarray(cfg['preference_centers'])[fixed.labels])


def test_theta_is_paired_across_all_settings_and_lineage_records_actual_centers(tmp_path):
    sources = [Source(config(space, law), alpha, 10, generate_users=False)
               for space in SPACES
               for law, alpha in [('zipf', 0.), ('zipf', .5), ('zipf', 1.), ('zipf', 1.5), ('sine', 0.)]]
    source = sources[0]
    lineage = source.seed_lineage()
    assert lineage.get('theta_protocol') == 'b4_orthogonal'
    rotation = np.asarray(lineage['theta_rotation_matrix'])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), rtol=0, atol=1e-14)
    base = np.asarray(source.config['preference_centers'])
    np.testing.assert_allclose(source.theta[::100, 6:], base[:, 6:] @ rotation, rtol=0, atol=1e-14)
    for other in sources:
        np.testing.assert_array_equal(source.theta, other.theta)
        assert other.seed_lineage()['theta_rotation_seed'] == lineage['theta_rotation_seed']
    actual_hash = hashlib.sha256(source.theta[::100].astype('<f8').tobytes()).hexdigest()
    assert lineage['theta_centers_sha256'] == actual_hash
    assert lineage['theta_base_centers_sha256'] == hashlib.sha256(base.astype('<f8').tobytes()).hexdigest()
    recorder = CaseRecorder(tmp_path / 'case', source.config, source, [])
    with np.load(recorder.directory / 'initial_environment.npz') as saved:
        np.testing.assert_array_equal(saved['theta'], source.theta)
    assert recorder.metadata['seed_lineage'] == lineage


@pytest.mark.parametrize('protocol', ['misspelled', None])
def test_invalid_theta_protocol_is_rejected(protocol):
    cfg = config()
    cfg['theta_protocol'] = protocol
    with pytest.raises(ValueError, match='theta_protocol'):
        Source(cfg, 0., 10, generate_users=False)


def test_b4_rotation_rejects_incompatible_geometry():
    cfg = empirical_config()
    cfg['theta_protocol'] = 'b4_orthogonal'
    with pytest.raises(ValueError, match='theta_protocol'):
        Source(cfg, 0., 10, generate_users=False)
