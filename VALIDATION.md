# Validation

Use Python 3.12 with the dependencies in `requirements.txt`. From the project
directory, run:

```bash
python verify.py
python -O verify.py
python -m pytest -q
```

`verify.py` checks the complete configuration matrix: three arm
spaces, five arrival settings, seeds 10--14, and seven methods. It also checks
the horizon, block size, certification coefficient, and random-stream protocols.

The test suite covers:

- Random-stream separation across seeds, deterministic replay, and block-aligned
  input prefixes in all three arm spaces.
- Gaussian and Bernoulli rewards, empirical certification, and direct-neighbor
  pooling.
- Action and state agreement between reference and accelerated implementations,
  including grouped execution.
- Compact recording, regret sampling, and source and output metadata.
- Reports for method subsets and multiple certification coefficients.
- Invalid-configuration rejection under normal and optimized Python execution.
- Seeded preference rotations: orthogonal matrices, preserved norms and
  inter-cluster distances, Bernoulli probability bounds, and consistent saved
  preference arrays.
- Environments and options of the experiments: Gaussian-perturbed contexts, the
  gap-input multiplier, the phase variants without a gap input, and the
  PersonalLLM environment with centered binary feedback; also the library options
  that the paper does not use (staggered-entry, churn and shifting-Zipf arrivals).
- Clean pooling (`clean_pooling`): certification times and pre-certification
  regret equal those of Full-history pooling, and each certified agent's shared
  statistics contain exactly its records after certification.
- CLUB deletion test for neighbours without observations (`club_test_unseen`):
  skipped by default; with the option, the edge is deleted when the served
  agent's estimate exceeds the width alpha (CB_i + 1).
- Campaign generators (`main`, `perturbed`, `pllm`): each reproduces its shipped
  configurations and task list byte for byte, and every task selects one seed and
  one method.
- Grouped execution (`campaigns/run_group.py`): a plan covers every task once,
  with one setting and seed per group; the task directories written from a
  grouped run match separate `run_task.py` runs file for file (recording,
  results, regret arrays and every snapshot), and the collector reproduces the
  separate runs' curves and results from them.
- Extensions (`tests/test_extensions.py`): pairwise pools with the pool disabled reproduce
  LC-CLUB-L exactly; pairwise provisional pools match their agents' and neighbours' records and
  join no two clusters on a small instance; the pairwise radius equals the radius of Eq. (12); the
  case runner is deterministic, records the requested snapshots, and its CLUB and SCLUB with
  explicit default coefficients equal the policies of `lcclub`; heterogeneity offsets are bounded
  by epsilon; the compass-search lattice and candidates.

Archive checks match all 525 endpoints against the stored curves, verify the selected
configurations against validation scores, check held-out and transfer seed coverage, and
compare stage maxima with Table 5. The phase tracker is also checked against
the uninstrumented policy on the same stream. Other tests generate their own inputs. The PersonalLLM environment test and the PersonalLLM
campaign-generator test need `data/pllm_catalog.npz` (see `data/README.md`) and are skipped
without it.

## Installation and sharing checks

```bash
python run.py --config configs/unit_sphere_sine.json --out outputs/smoke --smoke
python reproduce.py --runs outputs/smoke --out outputs/smoke_report
python run.py --config configs/unit_sphere_sine.json --out outputs/sharing --smoke-sharing
python reproduce.py --runs outputs/sharing --out outputs/sharing_report
```

The installation check runs all seven methods for 10,000 rounds. The sharing
check uses 20,000 rounds, 20 users, balanced shuffled arrivals, noiseless Gaussian
rewards, and C=0.5. It checks that both LC variants admit users and create direct
edges. These short runs exercise installation and functionality. Their effective
settings are recorded in the run manifests.

Each run includes a recording audit. Reports include input, output, and source
hashes in `report_manifest.json`.
