# Extensions

Experiments of the paper that need more than the campaign runner of `campaigns/`: new policies
(pairwise pools, UniCLUB with the rule of its released code, CLUB and SCLUB with explicit
coefficients, the theorem's configuration), several policies per run on shared streams, the
compass search, or a separate environment. Run every command from the repository root as a module
(`python -m extensions.<folder>.<script>`); everything imports the `lcclub` package of this
repository.

| Folder | Paper | Content |
|---|---|---|
| `pairwise_pools` | Tables 2, 3, 25 (row "+ pairwise pools"); Appendix C.7 | LC-CLUB-L with pairwise provisional pools, C = 1/2 |
| `phase_schedule` | Tables 2, 3, 25 (row "Phase-LC-CLUB-L") | Phase-LC-CLUB-L without a gap input, zeta = 2, C = 1/2 |
| `compass_search` | Tables 4–5 (Section 7.3), Table 26 and Appendix C.11 | equal-budget compass search, test and transfer |
| `perturbed_theory` | Table 20 (Appendix C.6) | Theorem 3's configuration and conservative diversity inputs on Gaussian-perturbed contexts |
| `theorem_regime` | Table 21 (Appendix C.6) | Theorem 3's configuration on a small instance where its count is reached |
| `certification_constant` | Table 22 (Appendix C.8) | C x lambda_hat sensitivity on the six main settings |
| `gap_input` | Table 23 (Appendix C.8) | gap input gamma, gamma/2, gamma/4 at the tuned constants |
| `heterogeneity` | Table 24 (Appendix C.9) | random within-cluster perturbations |

`core/` holds what they share:

- `cases.py`: a *case* is one (setting, seed) with a list of policies that share every input stream
  (its docstring lists the fields and policy families). The setting is one of `configs/` (or a
  PersonalLLM configuration of `campaigns/configs/pllm/`) with the case's users, horizon and seed.
  The output records the final regret and metrics of each policy, the regret at the fifths of the
  horizon (and at `extra_snapshots`), and hashes of the input streams.
- `run.py`: runs a case list locally, one case per process (`--workers`), resuming only completed
  cases with matching inputs. Keep quick checks in `runs/quick/` and full runs in `runs/` as
  shown in the individual guides.
- `pairwise.py`, `policies.py`: the policies above; `rows.py`, `tables.py`: table helpers.

Each folder has a README with the small and the full command. A case file is plain JSON, so the
cases can also be distributed over a cluster: run `python -m extensions.core.run CASES OUT
--indices i` for each index i. Sine arrivals need a number of users that divides the period
10^7 (e.g. 10, 20, 40, 50, 100, 250, 1000), and `--rounds` must be a multiple of 5,000 so that the
fifths of the horizon fall on the 1,000-round blocks.
