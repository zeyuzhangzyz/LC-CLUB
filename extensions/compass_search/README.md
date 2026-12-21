# Equal tuning budget: compass search

Tables 4 and 26 report the compass search results. Appendix C.11 also reports a separate search
for LC-CLUB-L with pairwise pools.

Each search minimizes mean final regret on seeds 110–112 with 250 users and 25M rounds. We search
each arm space separately under Zipf (α = 1) and uniform arrivals. CLUB, SCLUB and UniCLUB start
at their released constants of 1, (1, √2) and (1.75, 1.4), respectively. LC-CLUB-U, LC-CLUB-L,
Phase-LC-CLUB-L and the independent pairwise search start at C = 0.5.

The Zipf comparison uses budgets of 5, 10 and 15 configurations. The uniform comparison and
the independent pairwise comparison use a budget of 10. LinUCB stays fixed. The pairwise rows
of Tables 4 and 26 reuse LC-CLUB-L's selected C at each budget.

We test the selections on seeds 210–214 and transfer the Zipf selections at budget 10 to
1,000 users and 100M rounds on seeds 310–314 without retuning. Each run is a case of
`extensions/core/cases.py` with one policy. Verify input hashes before computing paired statistics.

[Validation scores](../../reference/validation.csv) and [test and transfer results](../../reference/tuning.csv)
are included. To regenerate Tables 4 and 26 and print the independent pairwise results, run

```bash
python -m extensions.compass_search.render reference/tuning.csv outputs/tables
```

Quick check (about a minute on 8 cores):

```bash
A="--users 20 --rounds 20000 --transfer-users 40 --transfer-rounds 20000 --max-iterations 2 --seeds 1 --workers 8"
M=UniCLUB-R,LC-CLUB-U,CLUB,SCLUB,LC-CLUB-L,Phase-LC-CLUB-L,LC-CLUB-L-PW
python -m extensions.compass_search.search run runs/quick/cs --arrival zipf_1 --methods $M $A
python -m extensions.compass_search.search run runs/quick/cs --arrival zipf_0 --methods $M $A
python -m extensions.compass_search.search test runs/quick/cs $A
python -m extensions.compass_search.search transfer runs/quick/cs $A
python -m extensions.compass_search.render runs/quick/cs outputs/quick/compass_search
```

For the full run, use `runs/cs` and `outputs/extensions/compass_search`. Replace `$A` with
`--workers N` for the available cores.
Approximate cost: validation runs take 5-15 CPU minutes each and a search evaluates up to about
25 configurations on three seeds, so the 28 searches take roughly 250 CPU hours; the tests about
60 and the transfer about 150 CPU hours. `show RESULTS` prints the search trajectories.

## Stage maxima in Table 5

After the full transfer run, use

```bash
python -m extensions.compass_search.phase_path runs/cs/transfer outputs/tables
```

The tracker counts undirected cross-cluster edges after each 1,000-round block. It uses labels
only for measurement. The table reports the range of the five per-seed maxima in each stage.
A zero applies only to the sampled graphs. The renderer expects the full five transfer seeds and
100M rounds. To use the ten archived phase runs, replace `runs/cs/transfer` with `reference/transfer`.
