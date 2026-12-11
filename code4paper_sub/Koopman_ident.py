# -*- coding: utf-8 -*-
"""Koopman_ident.py -- fit the causal Koopman predictor.

  koopman_model.npz  ->  W, mean, std, Dy, Dr, feat_dim, lambda
"""
import sys
import time
import numpy as np

sys.path.insert(0, '.')
import config
from koopman_ric_core import feat_at, one_step_rmse

DATA_FILE = config.DATA_DIR + '/koopman_data.npz'
MODEL_FILE = config.MODEL_DIR + '/koopman_model.npz'
DY, DR = 16, 8
RIDGE = 1e-3
LAMBDA = 0.85                     # joint-objective trade-off gain


def build_matrices(segs):
    """Gram matrices of the joint objective."""
    Xs, Xps, Rs, Ys = [], [], [], []
    for r_app, yt in segs:
        n = len(yt)
        k0 = max(DY, DR) - 1
        K = np.arange(k0, n - 1)
        X = np.stack([feat_at(yt, r_app, k) for k in K], axis=0)
        Xp = np.stack([feat_at(yt, r_app, k + 1) for k in K], axis=0)
        Rs.append(r_app[K + 1])
        Xs.append(X)
        Xps.append(Xp)
        Ys.append(yt[k0 + 1:])
    X = np.vstack(Xs)
    Xp = np.vstack(Xps)
    R = np.concatenate(Rs)
    Y = np.concatenate(Ys)

    mean, std = X.mean(0), X.std(0)
    std[std < 1e-12] = 1.0
    Phi = np.hstack([(X - mean) / std, np.ones((X.shape[0], 1))])
    Phip = np.hstack([(Xp - mean) / std, np.ones((Xp.shape[0], 1))])
    rmean, rstd = mean[DY], std[DY]
    Rstd = (R - rmean) / rstd
    Psi = np.hstack([Phi, Rstd[:, None]])

    d = Phi.shape[1]
    G = Phi.T @ Phi + 1e-12 * np.eye(d)
    gY = Phi.T @ Y
    gR = Phi.T @ Rstd
    cR = float(Rstd @ Rstd)
    RY = float(Rstd @ Y)
    PsiPsi = np.empty((d + 1, d + 1))
    PsiPsi[:d, :d] = G
    PsiPsi[:d, d] = gR
    PsiPsi[d, :d] = gR
    PsiPsi[d, d] = cR
    PsiTPhip = Psi.T @ Phip
    return dict(Phi=Phi, Phip=Phip, Psi=Psi, Y=Y, mean=mean, std=std,
                G=G, gY=gY, gR=gR, cR=cR, RY=RY, PsiPsi=PsiPsi,
                PsiTPhip=PsiTPhip, d=d)


def solve_output_row(mats, lam):
    """Causal output row  a  of the joint solution at gain lambda."""
    d = mats['d']
    alpha = (1.0 - lam) / d
    beta = lam
    mu = RIDGE
    G, gY, gR, cR, RY = mats['G'], mats['gY'], mats['gR'], mats['cR'], mats['RY']
    M = np.empty((d + 1, d + 1))
    M[:d, :d] = (alpha + beta) * G + mu * np.eye(d)
    M[:d, d] = alpha * gR
    M[d, :d] = alpha * gR
    M[d, d] = alpha * cR + mu
    rhs = np.concatenate([(alpha + beta) * gY, [alpha * RY]])
    x = np.linalg.solve(M, rhs)
    return x[:d]


def main():
    t0 = time.time()
    d = np.load(DATA_FILE, allow_pickle=True)
    freqs = d['freqs']
    r_app, y = d['r_app'], d['y']
    print('loaded %s: %d segments, total %d samples' % (DATA_FILE, len(freqs), sum(len(r) for r in r_app)))

    segs = [(r_app[i], y[i]) for i in range(len(freqs))]
    mats = build_matrices(segs)
    print('Gram matrices built (feat_dim = %d incl. bias) in %.1f s'
          % (mats['d'], time.time() - t0))

    a = solve_output_row(mats, LAMBDA)
    print('joint regression at lambda = %.2f done' % LAMBDA)

    np.savez(MODEL_FILE, W=a, mean=mats['mean'], std=mats['std'],
             Dy=DY, Dr=DR, feat_dim=mats['d'], lambda_=LAMBDA)
    print('saved -> %s' % MODEL_FILE)

    # in-training one-step accuracy per frequency (same as Koopman_ident.py)
    M = dict(W=a, mean=mats['mean'], std=mats['std'],
             Dy=DY, Dr=DR, feat_dim=mats['d'])
    print('\none-step RMSE on training frequencies [nm]:')
    vals = []
    for i, f in enumerate(freqs):
        v = one_step_rmse(M, y[i], r_app[i])
        vals.append(v)
        print('  %4.1f Hz : %8.1f nm' % (f, v))
    print('  mean   : %8.1f nm' % np.mean(vals))


if __name__ == '__main__':
    main()
