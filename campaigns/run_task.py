"""Run one campaign task (one setting, one seed, one method) and audit its recording.

Usage: python campaigns/run_task.py --config campaigns/configs/<campaign>/<task>.json --out DIR [--rounds N]
"""
import argparse, json, os, sys, tempfile
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[v] = '1'
os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, help='override the horizon, e.g. for a quick check')
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit('output exists; choose a new directory')
    from lcclub.runner import run
    from lcclub.audit_recording import audit_run
    config = json.loads(a.config.read_text())
    if a.rounds:
        config['rounds'] = a.rounds
    with tempfile.TemporaryDirectory(prefix='lcclub-') as tmp:
        eff = Path(tmp) / 'config.json'
        eff.write_text(json.dumps(config, indent=2) + '\n')
        run(eff, a.out, 'paper')
    audits = audit_run(a.out)
    if not audits:
        raise RuntimeError('no completed recorded case')
    (a.out / 'audit.json').write_text(json.dumps(audits, indent=2) + '\n')


if __name__ == '__main__':
    main()
