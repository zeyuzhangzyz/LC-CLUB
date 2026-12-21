<h1 align="center"><img src=".github/assets/lc-club.svg" alt="" width="50"> LC-CLUB</h1>

<p align="center"><strong>Local Certification for Clustering of Bandits</strong></p>

<p align="center">
  <a href="https://openreview.net/forum?id=OTn4LX7KlD" title="Frequency-Agnostic Online Clustering of Bandits via Local Certification"><img src=".github/assets/paper.svg" alt="ICLR 2027 paper"></a>
  <a href="#run-the-experiments"><img src=".github/assets/experiments.svg" alt="Run experiments"></a>
  <a href="https://github.com/zeyuzhangzyz/bandit-lib#local-certification"><img src=".github/assets/bandit-lib.svg" alt="Code in bandit-lib"></a>
</p>

<p align="center">Users can learn together without waiting for the least active user.</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="reference/figure2-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="reference/figure2.png">
    <img src="reference/figure2.png" alt="Figure 2. Local certification leaves 15 of 24 rounds for cluster learning. Waiting for all three users to certify leaves 10.">
  </picture>
</p>

## Quick start

Use Python 3.12 on Linux or macOS.

```bash
git clone https://github.com/zeyuzhangzyz/LC-CLUB.git
cd LC-CLUB
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

Run all seven main methods for 10,000 rounds and generate a report.

```bash
python run.py --config configs/unit_sphere_sine.json --out outputs/smoke --smoke
python reproduce.py --runs outputs/smoke --out outputs/smoke_report
```

<a id="reproduce-the-paper"></a>

## Run the experiments

Regenerate Figures 1 and 3–7 and Tables 2–18 and 26 from the [included results](reference/README.md).

```bash
python analysis/render_all.py --reference --out outputs/paper
```

The script writes PDF and PNG figures to `outputs/paper/figures/` and LaTeX tables to `outputs/paper/tables/`. See the [experiment guide](campaigns/README.md) and [extensions](extensions/README.md) to run new simulations and reproduce Tables 19–25.

To use [bandit-lib](https://github.com/zeyuzhangzyz/bandit-lib/blob/main/docs/lc-club.md), run this command from the LC-CLUB repository with `uv` installed.

```bash
uvx --from git+https://github.com/zeyuzhangzyz/bandit-lib@855bcc8 bandit-lib reproduce lc-club --paper-dir .
```

The default command rebuilds figures and tables from archived results. Add `--stage main --full` to run the main simulations. The [standalone bandit-lib example](https://github.com/zeyuzhangzyz/bandit-lib/blob/855bcc8/configs/lc_club.yaml) uses a smaller synthetic setting with single-level Zipf arrivals.

The simulator samples user arrivals in advance. With the same arrival model, a different seed or a different order of random draws (for example, when sampling arrivals round by round) can change the arrival sequence and lead to small differences in measured regret.

![Cumulative regret of LinUCB, CLUB, SCLUB and LC-CLUB-L under uniform, Zipf and sinusoidal arrivals](reference/figure1.png)

**Figure 1.** Cumulative regret over 100 million rounds on the raw sphere and constructed arm spaces.

### Pairwise pools and tuning

[Pairwise pools](extensions/pairwise_pools/README.md) let users share observations before certification when their estimates pass a pairwise test. At the default coefficient (C = 0.5), this reduces LC-CLUB-L's mean final regret by **16.6–20.8%** on the raw sphere and **39.0–55.9%** in the constructed space ([Tables 2–3](reference/README.md#pairwise-pools)).

**Table 4.** Mean final regret (×10³) over five held-out seeds. Each cell gives **raw sphere / constructed**. Lower is better.

| Method | Zipf (α = 1) | Uniform | Zipf transfer |
|---|---:|---:|---:|
| LinUCB | 84.93 / 369.7 | 92.74 / 443.5 | 333.0 / 1418 |
| CLUB | 83.46 / 369.8 | 69.56 / 194.9 | 332.5 / 1417 |
| SCLUB | 46.83 / 193.3 | 46.25 / 139.1 | 162.4 / 564.1 |
| UniCLUB | 86.34 / 370.1 | 58.47 / 337.3 | 366.4 / 1423 |
| LC-CLUB-U | 121.6 / 97.28 | 102.2 / 113.8 | 404.3 / 292.0 |
| LC-CLUB-L | 46.06 / 79.34 | 49.08 / 86.21 | 170.2 / 232.7 |
| LC-CLUB-L + pairwise pools | **37.79 / 69.33** | 43.74 / 84.30 | **127.2 / 162.3** |
| Phase-LC-CLUB-L | 38.43 / 70.45 | **37.26 / 66.65** | 139.6 / 198.6 |

[Compass search](extensions/compass_search/README.md) selects from up to 10 configurations per method and setting on three validation seeds. LinUCB stays fixed. Pairwise pools reuse LC-CLUB-L's selected coefficient. The test runs use 250 users and 25M rounds. The Zipf transfer runs use 1,000 users and 100M rounds without retuning.

[Search budgets and independent pairwise tuning](reference/README.md#tuning-and-transfer) · [Validation scores](reference/validation.csv) · [Test and transfer results](reference/tuning.csv)

## Repository structure

| Directory | Contents |
|---|---|
| [lcclub/](lcclub/) | LC-CLUB-U, LC-CLUB-L, Phase-LC-CLUB-L and baselines |
| [configs/](configs/) | 15 combinations of arm spaces and arrival models |
| [campaigns/](campaigns/README.md) | Full simulation commands and experiment schedules |
| [extensions/](extensions/README.md) | Pairwise pools, phase schedules, tuning and sensitivity experiments |
| [analysis/](analysis/) | Results collection, plotting and LaTeX table generation |
| [data/](data/README.md) | PersonalLLM data preparation for Table 25 |
| [tests/](VALIDATION.md) | Validation and reproducibility checks |

## License

The code is released under the [MIT License](LICENSE). The [PersonalLLM dataset](https://huggingface.co/datasets/namkoong-lab/PersonalLLM)
is licensed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

```bibtex
@inproceedings{zhang2027lcclub,
  title     = {Frequency-Agnostic Online Clustering of Bandits via Local Certification},
  author    = {Zhang, Zeyu and Liu, Maoli and Dai, Xiangxiang and Li, Zhuohua and
               Wang, Xuchuang and Liu, Xutong and Hajiesmaili, Mohammad and Lui, John C.S.},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=OTn4LX7KlD}
}
```
