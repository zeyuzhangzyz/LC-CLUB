"""Build the PersonalLLM arm catalog (CC-BY-4.0 data: namkoong-lab/PersonalLLM, Siah et al. 2024).

Arms are the 8 responses of a prompt; a response's context is the vector of its scores under the
10 reward models of the dataset. Each reward model is z-scored over all responses, scores are
centred within each prompt (only relative scores affect the choice), whitened with the covariance of
these contexts (computed from contexts only), and divided by the 99% quantile of the norm; the 1%
of contexts with larger norm are scaled back to norm 1. Persona j scores a response by reward model
j: theta_j = kappa * Sigma^{1/2} e_j / q99, so x^T theta_j = kappa * (centred z-score of RM j) / q99^2.
kappa is the largest scale for which 1/2 + x^T theta_j lies in [0, 1] for 99% of (arm, persona) pairs.

Usage: python campaigns/make_pllm_catalog.py TRAIN_PARQUET TEST_PARQUET data/pllm_catalog.npz
"""
import hashlib, json, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

RMS = ['gemma_2b', 'gemma_7b', 'mistral_raft', 'mistral_ray', 'mistral_weqweasdas', 'llama3_sfairx',
       'oasst_deberta_v3', 'beaver_7b', 'oasst_pythia_7b', 'oasst_pythia_1b']


def main(train, test, out):
    cols = [f'response_{k}_{rm}' for rm in RMS for k in range(1, 9)]
    df = pd.concat([pq.read_table(p, columns=cols + ['prompt_id']).to_pandas() for p in (train, test)])
    X = np.stack([np.stack([df[f'response_{k}_{rm}'].to_numpy(float) for rm in RMS], -1) for k in range(1, 9)], 1)
    assert np.isfinite(X).all() and X.shape[1:] == (8, 10)
    flat = X.reshape(-1, 10)
    Z = (X - flat.mean(0)) / flat.std(0)
    W = Z - Z.mean(1, keepdims=True)
    Sig = np.einsum('pki,pkj->ij', W, W) / (W.shape[0] * 8)
    ev, Q = np.linalg.eigh(Sig)
    Xw = W @ (Q @ np.diag(ev ** -0.5) @ Q.T)
    q99 = float(np.quantile(np.linalg.norm(Xw, axis=-1), 0.99))
    Xs = Xw / q99
    n = np.linalg.norm(Xs, axis=-1)
    Xs[n > 1] /= n[n > 1][:, None]
    P = (Q @ np.diag(ev ** 0.5) @ Q.T) / q99
    kappa = float(0.5 / np.quantile(np.abs(np.einsum('pkd,jd->pkj', Xs, P)), 0.99))
    centers = kappa * P
    lam = float(np.linalg.eigvalsh(np.einsum('pki,pkj->ij', Xs, Xs) / (Xs.shape[0] * 8))[0])
    D = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    gap = float(D[np.triu_indices(10, 1)].min())
    means = np.einsum('pkd,jd->pkj', Xs, centers)
    meta = dict(source='namkoong-lab/PersonalLLM (CC-BY-4.0)', reward_models=RMS, prompts=int(X.shape[0]),
                q99=q99, kappa=kappa, lambda_x=lam, gap=gap, center_norms=np.linalg.norm(centers, axis=1).tolist(),
                clipped_context_fraction=float(np.mean(n > 1)),
                clipped_mean_fraction=float(np.mean(np.abs(means) > 0.5)),
                parquet_sha256={p.rsplit('/', 1)[-1]: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (train, test)})
    np.savez(out, X=Xs, centers=centers, lambda_x=lam, gap=gap, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
