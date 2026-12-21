"""The extension drivers: pairwise pools, the case runner and the compass-search lattice."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from extensions.compass_search import search
from extensions.core import cases as C
from extensions.core import pairwise
from lcclub.certification import count_radius
from lcclub.environment import Source
from lcclub.policies import Policy
from lcclub.runner import prepare_batch


def drive(case, make):
    cfg = C.config_for(case)
    source = Source(cfg, cfg["alphas"][0], case["seed"])
    policies = make(cfg, source)
    batches = iter(source.batches())
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    while True:
        item, _, _ = prepare_batch(batches, h1, h2)
        if item is None:
            break
        start, batch = item
        for policy in policies:
            policy.step(batch, start)
    return policies, source


def small(space, rounds=60_000, users=40, seed=110):
    return dict(id="t", space=space, arrival="zipf_1", seed=seed, users=users, rounds=rounds, policies=[])


def test_pairwise_mode0_equals_lc_club_l():
    for space in ("unit_sphere", "constructed_h2a4b4"):
        (lc, p0), _ = drive(small(space), lambda cfg, src: [
            Policy(C._spec(cfg, src, "LC-CLUB-L", .2), src),
            pairwise.PairwisePolicy(C._spec(cfg, src, "LC-CLUB-L", .2), src, mode=0)])
        assert lc.regret == p0.regret
        for key in ("V", "b", "hats", "admitted", "adj", "pool_V", "pool_b", "admission_time"):
            np.testing.assert_array_equal(lc.state[key], p0.state[key])
        assert p0.prov["used"].sum() == 0


def test_pairwise_pools_are_consistent_and_within_clusters():
    for space in ("unit_sphere", "constructed_h2a4b4"):
        (pw,), _ = drive(small(space, rounds=120_000), lambda cfg, src: [
            pairwise.PairwisePolicy(C._spec(cfg, src, "LC-CLUB-L", .2), src, mode=1)])
        pw.audit_provisional()
        metrics = pw.metrics()
        assert metrics["provisional_actions"] > 0
        assert metrics["provisional_edge_FP"] == 0 and metrics["edge_FP"] == 0


def test_pairwise_radius_matches_lcclub():
    case = small("unit_sphere", rounds=10_000, users=20)
    cfg = C.config_for(case)
    source = Source(cfg, cfg["alphas"][0], 110)
    policy = pairwise.PairwisePolicy(C._spec(cfg, source, "LC-CLUB-L", .35), source, mode=1)
    params = policy.spec["radius_parameters"]
    for n in (0, 1, 10, 1000, 12345):
        assert abs(pairwise.count_radius(float(n), *policy.rp)
                   - count_radius(n * policy.spec["certification_increment"], params)) < 1e-12


def test_case_runner_pairs_streams_and_reproduces_lcclub():
    case = dict(id="t", space="constructed_h2a4b4", arrival="sine", seed=11, users=40, rounds=30_000,
                extra_snapshots=[29_000],
                policies=[dict(id="LinUCB", family="LinUCB"), dict(id="L", family="LC-CLUB-L", coefficient=.5),
                          dict(id="SCLUB", family="SCLUB", alpha=1., alpha_p=np.sqrt(2)),
                          dict(id="CLUB", family="CLUB", alpha=1., test_unseen=0),
                          dict(id="U", family="UniCLUB-R", deletion_factor=1., exploration_factor=1.),
                          dict(id="P", family="Phase-LC-CLUB-L", coefficient=.5, phase_alpha=2)])
    first, second = C.run_case(case), C.run_case(case)
    strip = lambda data: [{k: v for k, v in r.items() if k != "cpu_seconds"} for r in data["results"]]
    assert strip(first) == strip(second) and first["stream"] == second["stream"]
    assert set(first["checkpoints"]) == {"6000", "12000", "18000", "24000", "29000", "30000"}
    # The native CLUB and SCLUB at their default coefficients equal the policies of lcclub.
    (club, sclub), _ = drive(case, lambda cfg, src: [Policy(C._spec(cfg, src, "CLUB"), src),
                                                     Policy(C._spec(cfg, src, "SCLUB"), src)])
    by_id = {r["id"]: r["regret"] for r in first["results"]}
    assert abs(by_id["CLUB"] - club.regret) < 1e-9 and abs(by_id["SCLUB"] - sclub.regret) < 1e-9


def test_resume_checks_case_and_completion(tmp_path):
    from extensions.core.run import _one

    case = small("unit_sphere", rounds=5000, users=20)
    case["policies"] = [search.candidate("LC-CLUB-L", (.5,))]
    assert _one((case, tmp_path))[1] == "done"
    path = tmp_path / "t.json"
    original = path.read_bytes()
    assert _one((case, tmp_path))[1] == "exists"
    for change in (dict(rounds=10000), dict(seed=111), dict(policies=[search.candidate("LC-CLUB-L", (.25,))])):
        assert "different settings" in _one(({**case, **change}, tmp_path))[1]
    assert path.read_bytes() == original
    path.write_text(json.dumps(dict(case=case, results=[])))
    assert "Incomplete case" in _one((case, tmp_path))[1]


@pytest.mark.parametrize("module", ["gap_input", "perturbed_theory", "heterogeneity",
                                    "certification_constant", "theorem_regime"])
def test_case_generators_create_output_directory(module, tmp_path):
    out = tmp_path / "new" / "cases.json"
    command = ["regime", "cases"] if module == "theorem_regime" else ["cases"]
    subprocess.run([sys.executable, "-m", f"extensions.{module}.{command[0]}", *command[1:], str(out)],
                   check=True, cwd=C.ROOT)
    assert json.loads(out.read_text())[0]["rounds"] > 0


def test_search_propagates_failed_validation(tmp_path):
    folder = tmp_path / "zipf_1" / "val"
    folder.mkdir(parents=True)
    for space in search.SPACES:
        case = search.case("val", space, "zipf_1", 110, search.candidate("LC-CLUB-L", (.5,)), search.TUNING)
        C.write_json(dict(case=case), folder / f"{case['id']}.json")
    with pytest.raises(RuntimeError, match="different settings"):
        search.main(["run", str(tmp_path), "--methods", "LC-CLUB-L", "--seeds", "1",
                     "--users", "20", "--rounds", "5000", "--max-iterations", "1"])


def test_search_rejects_partial_or_incompatible_selections(tmp_path):
    with pytest.raises(ValueError, match="No search"):
        search.main(["test", str(tmp_path)])
    folder = tmp_path / "zipf_1"
    folder.mkdir()
    path = folder / "trajectory-unit_sphere-LC-CLUB-L.json"
    C.write_json(dict(done=False), path)
    with pytest.raises(ValueError, match="not finished"):
        search.main(["test", str(tmp_path)])
    C.write_json(dict(done=True, protocol=dict(tuning=dict(users=20, rounds=5000))), path)
    with pytest.raises(ValueError, match="Protocol mismatch"):
        search.main(["transfer", str(tmp_path)])


def test_heterogeneity_offsets_are_bounded_and_shared():
    case = dict(small("unit_sphere", rounds=1_000), epsilon=.05)
    cfg = C.config_for(case)
    source = Source(cfg, cfg["alphas"][0], 210)
    base = source.theta.copy()
    C.perturb(source, .05)
    offsets = np.linalg.norm(source.theta - base, axis=1)
    assert offsets.max() <= .05 + 1e-15 and offsets.min() > 0
    np.testing.assert_array_equal(C.heterogeneity_offsets(source), C.heterogeneity_offsets(source))


def test_compass_lattice_and_candidates():
    assert search.value("SCLUB", (4, -4)) == (2., .5)
    assert search.candidate("SCLUB", (4., 2.))["alpha_p"] == 2. * np.sqrt(2)
    assert search.candidate("Phase-LC-CLUB-L", (.5,))["phase_alpha"] == 2
    assert search.candidate("CLUB", (1.,))["test_unseen"] == 1


def test_phase_checkpoint_tracking_preserves_actions():
    case = small("unit_sphere", rounds=20_000, users=20)
    cfg = C.config_for(case)
    source = Source(cfg, cfg["alphas"][0], case["seed"])
    tracked = C.make_policy(dict(family="Phase-LC-CLUB-L", coefficient=.044194), cfg, source)
    plain = Policy(tracked.spec, source)
    maxima = np.zeros_like(tracked.stage_counts)
    for start, batch in source.batches():
        np.testing.assert_array_equal(plain.step(batch, start, trace=True),
                                      tracked.step(batch, start, trace=True))
        i, j = np.nonzero(np.triu(plain.state["adj"], 1))
        cross = np.count_nonzero(source.labels[i] != source.labels[j])
        stage = int(plain.stage[0])
        maxima[stage] = max(cross, maxima[stage])
    metrics = tracked.metrics()
    assert maxima.max() > 0 and stage >= 1
    assert metrics["blocks"] == 20
    assert metrics["cross_pairs_max_by_stage"] == maxima.tolist()


@pytest.mark.parametrize("group, label", [("phase", "Phase-LC-CLUB-L"), ("pairwise", r"\quad + pairwise pools")])
def test_extension_rows_use_paper_labels(tmp_path, group, label):
    from extensions.core.rows import render

    render(C.ROOT / "reference" / group, tmp_path, label)
    rows = [line for line in (tmp_path / "main_rows.tex").read_text().splitlines() if not line.startswith("%")]
    assert len(rows) == 2 and all(line.startswith(label + " & ") for line in rows)
    assert not (tmp_path / "pllm_rows.tex").exists()


def test_paper_phase_path():
    from extensions.compass_search.phase_path import summarize

    raw, constructed = summarize(C.ROOT / "reference" / "transfer")
    assert raw[:2] == ([172, 306, 528, 907, 1576],
                       [(330, 437), (1708, 2282), (888, 981), (2, 17), (0, 0)])
    assert constructed[:2] == ([192, 340, 562, 901, 1425],
                               [(293, 397), (1243, 1537), (28, 72), (0, 0), (0, 0)])
    assert [round(100 * row[2], 1) for row in (raw, constructed)] == [80.5, 76.5]


def test_reference_tuning_covers_test_and_transfer():
    from extensions.compass_search.render import ROWS, archived_selections

    chosen, values = archived_selections(C.ROOT / "reference" / "tuning.csv")
    for method, _ in ROWS:
        for space in search.SPACES:
            for arrival in ("zipf_1", "zipf_0"):
                budgets = search.BUDGETS if method != "LinUCB" and arrival == "zipf_1" else (10,)
                for budget in budgets:
                    pid = chosen[arrival, space, method, budget]
                    assert len(values["test", space, arrival, pid]) == 5
                    if arrival == "zipf_1" and budget == 10:
                        assert len(values["transfer", space, arrival, pid]) == 5


def test_archived_tuning_uses_validation_minima():
    import csv
    from statistics import mean

    from extensions.compass_search.render import archived_selections

    folder = C.ROOT / "reference"
    chosen, _ = archived_selections(folder / "tuning.csv")
    scores = {}
    with (folder / "validation.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["arrival"], row["space"], row["method"]
            trials = scores.setdefault(key, [])
            assert int(row["trial"]) == len(trials) + 1
            score = mean(float(row[f"regret_{s}"]) for s in search.VALIDATION)
            np.testing.assert_allclose(score, float(row["mean_validation_regret"]), rtol=1e-12)
            trials.append((score, row["policy_id"]))

    own = "LC-CLUB-L-PW (own search)"
    for arrival in ("zipf_1", "zipf_0"):
        for space in search.SPACES:
            for method in (*search.DEFAULT_METHODS, own):
                trials = scores[arrival, space, method]
                budgets = search.BUDGETS if arrival == "zipf_1" and method != own else (10,)
                for budget in budgets:
                    _, best = min(trials[:budget], key=lambda trial: trial[0])
                    assert chosen[arrival, space, method, budget] == best
                    if method == "LC-CLUB-L":
                        pw = chosen[arrival, space, "LC-CLUB-L-PW", budget]
                        assert pw == best.replace("LC-CLUB-L_", "LC-CLUB-L-PW_")


def test_reference_curves_match_all_endpoints():
    import json

    folder = C.ROOT / "reference" / "main"
    summary = json.loads((folder / "report.json").read_text())["summaries"]
    records = json.loads((folder / "records.json").read_text())
    regrets = {(tuple(r["key"]), r["policy"]): r["result"]["regret"] for r in records}
    assert len(regrets) == len(records) == 525 and len(summary) == 105
    with np.load(folder / "curves.npz", allow_pickle=False) as arrays:
        assert arrays["rounds"][-1] == 100_000_000
        for row in summary:
            key = tuple(row[k] for k in ("arm_space", "reward_model", "users", "arrival", "alpha"))
            actual = arrays[row["setting_id"] + "__" + row["policy"]][:, -1]
            assert row["seeds"] == list(range(10, 15))
            np.testing.assert_array_equal(actual, [regrets[key + (s,), row["policy"]] for s in row["seeds"]])
