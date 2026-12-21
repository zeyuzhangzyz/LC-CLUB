"""Shared helpers for the campaign generators: each writes one JSON configuration per
(setting, seed, method) task to campaigns/configs/<campaign>/ and a task list to
campaigns/tasks/<campaign>.json. Run a task with campaigns/run_task.py.
Set LCCLUB_CAMPAIGN_DIR to write configs/ and tasks/ elsewhere (used by the tests)."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('LCCLUB_CAMPAIGN_DIR', ROOT / 'campaigns'))
SEEDS = [10, 11, 12, 13, 14]
SEVEN = ['LinUCB', 'Oracle', 'CLUB', 'SCLUB', 'UniCLUB', 'LC-CLUB-U_C0.5', 'LC-CLUB-L_C0.5']


def base(space, arrival):
    """One of the 15 main configurations in configs/."""
    return json.loads((ROOT / 'configs' / f'{space}_{arrival}.json').read_text())


class Writer:
    def __init__(self, campaign, rounds):
        self.campaign, self.rounds, self.tasks = campaign, rounds, []
        self.out = OUT / 'configs' / campaign
        self.out.mkdir(parents=True, exist_ok=False)

    def add(self, name, cfg, **fields):
        cfg = dict(cfg, rounds=self.rounds, workers=1)
        (self.out / f'{name}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        self.tasks.append(dict(task_id=name, config=f'campaigns/configs/{self.campaign}/{name}.json', **fields))

    def close(self):
        path = OUT / 'tasks' / f'{self.campaign}.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(tasks=self.tasks), indent=2) + '\n')
        print(f'{self.campaign}: {len(self.tasks)} tasks')
