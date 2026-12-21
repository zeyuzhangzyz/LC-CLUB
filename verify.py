import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    settings = set()
    configs = list((ROOT / 'configs').glob('*.json'))
    require(len(configs) == 15, 'expected 15 configurations')
    policies = {'LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'UniCLUB', 'LC-CLUB-U_C0.5', 'LC-CLUB-L_C0.5'}
    for path in configs:
        cfg = json.loads(path.read_text())
        require((cfg['users'], cfg['clusters'], cfg['d'], cfg['arms']) == (1000, 10, 10, 40),
                f'{path.name}: expected users=1000, clusters=10, d=10, arms=40')
        require(cfg['rounds'] == 100_000_000 and cfg['block'] == 1000,
                f'{path.name}: unexpected horizon or block size')
        require(cfg['seeds'] == list(range(10, 15)), f'{path.name}: expected seeds 10--14')
        require(cfg['certification']['coefficients'] == [0.5], f'{path.name}: expected C=0.5')
        require(len(cfg['selected_policy_ids']) == 7 and set(cfg['selected_policy_ids']) == policies,
                f'{path.name}: expected all seven policy IDs exactly once')
        require(cfg['rng_protocol'] == 'seedsequence', f'{path.name}: incorrect RNG protocol')
        require(cfg['theta_protocol'] == 'b4_orthogonal', f'{path.name}: incorrect theta protocol')
        law = cfg.get('arrival', {}).get('model', 'zipf')
        require(len(cfg['alphas']) == 1, f'{path.name}: expected one arrival setting')
        settings.add((cfg['arm_space'], law, None if law == 'sine' else cfg['alphas'][0]))
    expected = {(space, law, alpha)
                for space in ('unit_sphere', 'constructed_h2a4b4', 'augmented_unit_sphere')
                for law, alpha in [('zipf', 0), ('zipf', .5), ('zipf', 1), ('zipf', 1.5), ('sine', None)]}
    require(settings == expected, 'configuration matrix is incomplete or contains duplicate settings')
    print('Verified all 15 experiment configurations.')


if __name__ == '__main__':
    main()
