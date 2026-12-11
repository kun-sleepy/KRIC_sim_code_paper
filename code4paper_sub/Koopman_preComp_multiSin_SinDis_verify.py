# -*- coding: utf-8 -*-
"""Koopman_preComp_multiSin_SinDis_verify.py -- prediction-only Koopman
compensation on the six-frequency mixed-sine trajectory under a two-tone force
disturbance at 10 and 22 Hz.

Same scheme as Koopman_preComp_multiSin_verify.py.  The disturbance is the same
deterministic two-tone sequence used by the other SinDis-verify scripts.

Run:  python Koopman_preComp_multiSin_SinDis_verify.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, '.')
import config
config.PLANT['i_sat'] = 8.0
I_SAT = 8.0

from controller import get_calibrated_controller
from plant import PlantState, integrate_interval, quantize
from koopman_ric_core import (DY, DR, FS, feat_at)

from Koopman_RICComp_multiSin_verify import (draw_freqs, build_traj, load_model)

ctrl, _ = get_calibrated_controller()
# Learning gain of the reference scheme, used as published and NOT tuned here.
GAMMA = 4.5
GAMMA_SENS = (4.2, 4.4, 4.5, 4.6, 4.8)     # printed for reference only
T_WARM = 2.0
T_SKIP = 2.0

MAT_DIR = os.path.join(config.BASE_DIR, 'paper_data')
MAT_FILE = 'Koopman_preComp_multiSin_SinDis_verify.mat'

FREQS_DIST = (10.0, 22.0)      # disturbance tones [Hz]
DIST_AMP_TOT = 0.6             # combined peak amplitude [N]
DIST_PHASE = (0.0, 0.0)


def make_dist(n):
    """Two-tone force disturbance, equal share per tone."""
    t = np.arange(n) / FS
    nf = len(FREQS_DIST)
    d = np.zeros(n)
    for f_, p_ in zip(FREQS_DIST, DIST_PHASE):
        d += (DIST_AMP_TOT / nf) * np.sin(2 * np.pi * f_ * t + p_)
    return d


def run_pid(r, dist=None, seed=5):
    """PID alone on the same trajectory and the same disturbance."""
    n = len(r)
    if dist is None:
        dist = np.zeros(n)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    y_true = np.zeros(n)
    for k in range(n):
        y_true[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        u = np.clip(ctrl.step(r[k], ym), -I_SAT, I_SAT)
        integrate_interval(st, u, dist=dist[k])
    return y_true


def predict1(M, y_arr, r_arr, k):
    """Causal one-step prediction y_hat(k+1)."""
    z = feat_at(y_arr, r_arr, k)
    zn = np.concatenate([(z - M['mean']) / M['std'], [1.0]])
    return float(zn @ M['W'])


def run_precomp(r, M, gamma, seed=7, full=False, dist=None):
    """Direct one-tick prediction-error compensation (reference scheme).

    y_hat(k+1) is predicted from the measured state and the corrected
    reference of the current tick, and gamma times the predicted error is
    added to r_corr(k+1).  full=True also returns the prediction and the
    corrected reference.
    """
    n = len(r)
    if dist is None:
        dist = np.zeros(n)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    r_corr = r.copy()
    y_arr = np.zeros(n + 4)
    y_true = np.zeros(n)
    y_pred1 = np.full(n, np.nan) if full else None
    k0 = max(DY, DR)
    for k in range(n):
        y_true[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        y_arr[k] = ym
        if k >= k0 and k + 1 < n:
            yh = predict1(M, y_arr, r_corr, k)              # y_hat(k+1)
            if full:
                y_pred1[k + 1] = yh
            e_pred = r[k + 1] - yh
            r_corr[k + 1] = np.clip(r_corr[k + 1] + gamma * e_pred,
                                    -0.6e-3, 0.6e-3)
        u = np.clip(ctrl.step(r_corr[k], ym), -I_SAT, I_SAT)
        integrate_interval(st, u, dist=dist[k])
    if full:
        return y_true, y_pred1, r_corr
    return y_true


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import savemat

    M = load_model()
    freqs = draw_freqs()
    r, t, amps = build_traj(freqs)
    n_w = int(T_WARM * FS)
    n_skip = int(T_SKIP * FS)
    st_ = n_w + n_skip
    m = np.arange(st_, len(r))
    print('model loaded; 6 random frequencies (seed 37): %s' %
          ' '.join('%.0f' % f for f in freqs))
    dist = make_dist(len(r))
    print('mixed peak |r| %.0f um; stable window t>=%.1f s (n=%d)'
          % (np.max(np.abs(r[n_w:])) * 1e6, st_ / FS, len(m)))
    print('two-tone disturbance %s Hz, %.1f N total peak'
          % ('/'.join('%.0f' % f for f in FREQS_DIST), DIST_AMP_TOT))

    # ---- gain sensitivity of the reference scheme (informative only) ----
    print('\n=== gain sensitivity (the scheme is run at gamma=%.2f) ===' % GAMMA)
    for g in GAMMA_SENS:
        yc = run_precomp(r, M, g, dist=dist)
        rms = np.sqrt(np.mean(((r - yc)[m]) ** 2)) * 1e9
        print('  gamma %.2f : %10.1f nm%s'
              % (g, rms, '   <- used' if g == GAMMA else ''))

    # ---- verification at the published gain ----
    y_pid = run_pid(r, dist=dist)
    y_pre, y_pred, r_corr = run_precomp(r, M, GAMMA, full=True, dist=dist)
    e_pred = y_pre - y_pred
    e_track = r - y_pre
    best_rms = np.sqrt(np.mean(e_track[m] ** 2)) * 1e9
    e_pid = r - y_pid
    print('\n=== prediction-only compensation, Meng-2024 direct scheme '
          '(gamma=%.2f) [nm] ===' % GAMMA)
    print('  pred RMSE %7.1f | preComp track %7.1f | PID %8.1f'
          % (np.sqrt(np.nanmean(e_pred[m] ** 2)) * 1e9,
             np.sqrt(np.mean(e_track[m] ** 2)) * 1e9,
             np.sqrt(np.mean(e_pid[m] ** 2)) * 1e9))

    # spectral decomposition (fundamentals + intermodulation)
    seg_r = e_track[m]
    seg_p = e_pid[m]
    fs = FS
    N = len(seg_r)
    Xr = np.fft.rfft(seg_r)
    Xp = np.fft.rfft(seg_p)
    cand = set(freqs.tolist())
    for i, fi in enumerate(freqs):
        cand.add(2 * fi)
        for j, fj in enumerate(freqs):
            if j > i:
                cand.add(fi + fj)
                cand.add(abs(fi - fj))
    cand = sorted(c for c in cand if 0.5 <= c <= 30.0)
    print('\n  component error amplitude [nm]  (PID vs preComp):')
    comp_rows = []
    for c in cand:
        def a_(X):
            return 2.0 * np.abs(X[int(round(c * N / fs))]) / N
        ap, ar = a_(Xp) * 1e9, a_(Xr) * 1e9
        tag = 'fund' if c in freqs else ('harm' if c in [2 * f for f in freqs]
                                          else 'inter')
        comp_rows.append((c, ap, ar))
        if ar > 20 or ap > 500:
            print('  %-12s %-12.1f %-12.1f' % ('%.2f %s' % (c, tag), ap, ar))

    # ---- stable-window slices (t re-zeroed) ----
    ts = t[m] - t[m][0]
    ys = y_pre[m]
    yps = y_pred[m]
    rs = r[m]
    eps = e_pred[m]
    ets = e_track[m]
    epids = e_pid[m]
    rcs = r_corr[m]
    ss = np.full(len(m), np.nan)              # no sensitivity in preComp

    # figures
    outdir = config.RESULT_DIR
    os.makedirs(outdir, exist_ok=True)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(11.5, 10.5))
    ax1.plot(ts, ys * 1e6, 'k', lw=0.5, label='actual y')
    ax1.plot(ts, yps * 1e6, 'r--', lw=0.3, alpha=0.8, label='predicted y\'')
    ax1.plot(ts, rs * 1e6, '0.7', lw=0.4, alpha=0.6, label='reference r')
    ax1.set_ylabel('position [um]')
    ax1.set_title('ONLINE Koopman prediction-only compensation (gamma=%.2f) '
                  'on 6-freq mixed sine (stable window)'
                  % GAMMA)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.plot(ts, eps * 1e9, 'b', lw=0.3)
    ax2.set_ylabel('pred err [nm]')
    ax2.grid(alpha=0.3)
    ax3.plot(ts, ets * 1e9, 'm', lw=0.4, label='preComp track err')
    ax3.plot(ts, epids * 1e9, '0.6', lw=0.4, alpha=0.7, label='PID only')
    ax3.set_ylabel('track err [nm]')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(alpha=0.3)
    ax4.semilogy([r_[0] for r_ in comp_rows], [r_[1] for r_ in comp_rows],
                 color='0.5', marker='.', ls='-', lw=1.0,
                 label='PID err spectrum')
    ax4.semilogy([r_[0] for r_ in comp_rows], [r_[2] for r_ in comp_rows],
                 color='m', marker='.', ls='-', lw=1.0,
                 label='preComp err spectrum')
    ax4.set_xlabel('frequency [Hz]')
    ax4.set_ylabel('error amplitude [nm]')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir,
                             'Koopman_preComp_multiSin_SinDis_verify.png'), dpi=150)
    plt.close(fig)
    print('\nfigure saved -> %s/Koopman_preComp_multiSin_SinDis_verify.png' % outdir)

    # ---- .mat with the SAME data items as the RIC verify (s = NaN) ----
    os.makedirs(MAT_DIR, exist_ok=True)
    savemat(os.path.join(MAT_DIR, MAT_FILE),
            dict(r=rs, y=ys, y_pred=yps, e=eps, e_track=ets, dist=dist[m],
                 e_track_pid=epids, s=ss, r_corr=rcs, t=ts,
                 fs=float(FS), warm_start=float(T_WARM),
                 stable_start=float(st_ / FS),
                 freqs=freqs, amps=amps,
                 gamma=float(GAMMA), n_iter=0, i_sat=float(I_SAT),
                 Np=1.0, Nc=0.0,
                 gamma_grid=np.array(GAMMA_SENS),
                 best_rms=float(best_rms),
                 dist_freqs=np.array(FREQS_DIST),
                 dist_amp_total=float(DIST_AMP_TOT)))
    print('saved -> %s/%s (stable window, t re-zeroed at %.2f s)' %
          (MAT_DIR, MAT_FILE, st_ / FS))


if __name__ == '__main__':
    main()
