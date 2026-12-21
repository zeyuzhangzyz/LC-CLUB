"""Sensitivity to the certification constant C and the diversity proxy lambda_hat (Table 22).

    python -m extensions.certification_constant.cases OUT.json [--users 100] [--arrivals zipf_0,sine]

Six main settings (raw sphere and constructed space; Zipf 0, Zipf 1, Sine), seeds 10-14, u = 1000,
T = 1e8, on the streams of Section 7. Per (setting, seed): one LinUCB case and one case per proxy
lambda_hat in {lambda_x/4, lambda_x/2, lambda_x} holding LC-CLUB-L with C in {0.25, 0.5, 1}.
--users 100 with --arrivals zipf_0,sine gives the 100-agent runs quoted in Appendix C.8.
"""
import argparse
import json
from pathlib import Path

SPACES = ("unit_sphere", "constructed_h2a4b4")
ARRIVALS = ("zipf_0", "zipf_1", "sine")
SEEDS = (10, 11, 12, 13, 14)
COEFFICIENTS = (.25, .5, 1.)
# factor on the default proxy lambda_hat = lambda_x / 2
DIVERSITY = {.5: "lambda_x/4", 1.: "lambda_x/2", 2.: "lambda_x"}


def lc(c, kappa):
    return dict(id=f"LC-CLUB-L_C{c:g}_div{kappa:g}", family="LC-CLUB-L", coefficient=c, diversity=kappa)


def cases(users=1000, arrivals=ARRIVALS):
    out = []
    for space in SPACES:
        for arrival in arrivals:
            for seed in SEEDS:
                common = dict(space=space, arrival=arrival, seed=seed, users=users, rounds=100_000_000)
                out.append(dict(id=f"proxy-{space}-{arrival}-{seed}-u{users}-LinUCB",
                                policies=[dict(id="LinUCB", family="LinUCB")], **common))
                for kappa in DIVERSITY:
                    out.append(dict(id=f"proxy-{space}-{arrival}-{seed}-u{users}-div{kappa:g}",
                                    policies=[lc(c, kappa) for c in COEFFICIENTS], **common))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("out", type=Path)
    cli.add_argument("--users", type=int, default=1000)
    cli.add_argument("--arrivals", default=",".join(ARRIVALS))
    args = cli.parse_args()
    result = cases(args.users, tuple(args.arrivals.split(",")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{args.out}: {len(result)} cases")
