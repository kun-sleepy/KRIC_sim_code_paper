# -*- coding: utf-8 -*-
"""OfflineILC_multiSin_verify.py -- OFFLINE P-type ILC (reference-shaping) on
the SAME six-frequency mixed-sine trajectory as the Koopman-RIC / preComp /
INV-RIC verify scripts.  The converged tracking accuracy serves as the
offline REFERENCE-PRECISION baseline for the online methods.
Run:  python OfflineILC_multiSin_verify.py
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
from scipy.signal import butter, filtfilt

from Koopman_RICComp_multiSin_verify import (draw_freqs, build_traj, run_pid,
                                             FS, T_WARM, T_SKIP)

ctrl, _ = get_calibrated_controller()

GAMMA = 0.75           # ILC learning gain
F_LP = 100               # Q-filter bandwidth [Hz]
N_ILC = 15              # maximum number of learning trials
N_MIN = 5               # minimum trials before early stop is allowed
TOL_DRIFT = 2.0         # early stop: current RMS > best + TOL_DRIFT [nm]
                        # (P-type ILC noise accumulation makes the tail drift
                        #  up after the plateau; we deliver the plateau best)
R_LIM = 0.6e-3          # command / reference limit [m] (+-0.6 mm)
T_PAD = 2.0             # extended execution [s]: trials run T_PAD longer than
                        #  the data window so the finite-time END-EFFECT (the
                        #  terminal command wander / Q-filter edge, which made
                        #  the last ~0.1 s of the window blow up) develops
                        #  OUTSIDE the data window.  The data window (length,
                        #  time range) stays exactly the original one.

MAT_DIR = os.path.join(config.BASE_DIR, 'paper_data')
MAT_FILE = 'OfflineILC_multiSin_verify.mat'


def q_filter(x):
    """Zero-phase F_LP-Hz 2nd-order Butterworth low-pass (ILC Q filter)."""
    b, a = butter(2, F_LP / (FS / 2.0))
    return filtfilt(b, a, x)


def run_trial(c, seed=7):
    """One closed-loop trial tracking the command trajectory c [m].
    Returns the (noiseless) true output y."""
    n = len(c)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    y = np.zeros(n)
    for k in range(n):
        y[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        u = np.clip(ctrl.step(c[k], ym), -I_SAT, I_SAT)
        integrate_interval(st, u)
    return y


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import savemat

    freqs = draw_freqs()
    r, t, amps = build_traj(freqs)
    n_w = int(T_WARM * FS)
    st_ = n_w + int(T_SKIP * FS)
    m = np.arange(st_, len(r))
    print('offline P-type ILC (reference shaping): gamma=%.2f, '
          'Q = %g Hz zero-phase Butterworth(2); 6 freqs: %s'
          % (GAMMA, F_LP, ' '.join('%.0f' % f for f in freqs)))
    print('mixed peak |r| %.0f um; stable window t>=%.1f s (n=%d)'
          % (np.max(np.abs(r[n_w:])) * 1e6, st_ / FS, len(m)))

    # ---- extended execution horizon: the 6-freq mixture is 1 Hz periodic
    #      (all frequencies integer Hz), so it continues seamlessly for
    #      T_PAD s; the DATA WINDOW (indices m, t range) is unchanged. ----
    n = len(r)
    n_ext = n + int(round(T_PAD * FS))
    r_ext = np.concatenate([r] + [r[n - FS:]] * int(round(T_PAD)))
    assert len(r_ext) == n_ext
    print('extended execution: +%.1f s tail (n_ext=%d); data window '
          'unchanged t>=%.1f s (n=%d)' % (T_PAD, n_ext, st_ / FS, len(m)))

    # ---- PID baseline (same seed as all other verify mats) ----
    y_pid = run_pid(r)
    e_pid = r - y_pid
    rms_pid = np.sqrt(np.mean(e_pid[m] ** 2)) * 1e9
    print('\n=== PID baseline (trial 0): %.1f nm ===' % rms_pid)

    # ---- ILC trials over the EXTENDED horizon ----
    c = r_ext.copy()                           # learn over the full horizon
    hist = []                                  # stable-window RMS [nm]
    y_best, c_best = None, None
    rms_best, i_best = np.inf, 0
    for j in range(N_ILC):
        y_ext = run_trial(c, seed=7)           # n_ext samples
        e_ext = r_ext - y_ext
        y, e = y_ext[:n], e_ext[:n]            # data-window part
        rms = np.sqrt(np.mean(e[m] ** 2)) * 1e9
        hist.append(rms)
        if rms < rms_best:
            rms_best, i_best = rms, j
            y_best, c_best = y.copy(), c[:n].copy()
        print('trial %2d : stable track %9.1f nm%s'
              % (j, rms, '   <- best' if j == i_best else ''))
        if j >= N_MIN and rms > rms_best + TOL_DRIFT:
            print('  -> stopped: noise drift after plateau '
                  '(%.1f > %.1f + %.1f nm)' % (rms, rms_best, TOL_DRIFT))
            break
        if j < N_ILC - 1:
            c_next = q_filter(c + GAMMA * e_ext)   # over the extended vector,
            c = np.clip(c_next, -R_LIM, R_LIM)     # end effect stays in tail
    n_tr = len(hist)
    rms_last = hist[-1]
    y_final, c_final = y_best, c_best          # deliver the plateau best
    rms_final = rms_best
    # end-effect check INSIDE the delivered data window (should be flat now)
    e_fin = r - y_final
    m05 = m[m >= n - int(0.5 * FS)]
    m01 = m[m >= n - int(0.1 * FS)]
    rms_e05 = np.sqrt(np.mean(e_fin[m05] ** 2)) * 1e9
    rms_e01 = np.sqrt(np.mean(e_fin[m01] ** 2)) * 1e9
    print('\n=== ILC plateau best: trial %d, track %.1f nm (last %.1f nm, '
          '%d trials, PID %.1f nm) ==='
          % (i_best, rms_final, rms_last, n_tr, rms_pid))
    print('  window end-block RMS: last 0.5 s %.1f nm | last 0.1 s %.1f nm'
          % (rms_e05, rms_e01))

    e_track = r - y_final
    # no online predictor in ILC: pred err / oracle one-step are not defined
    y_pred_full = np.full(len(r), np.nan)
    e_pred_full = np.full(len(r), np.nan)

    # spectral decomposition of the final tracking error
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
    print('\n  component error amplitude [nm]  (PID vs ILC):')
    comp_rows = []
    for c_ in cand:
        def a_(X):
            return 2.0 * np.abs(X[int(round(c_ * N / fs))]) / N
        ap, ar = a_(Xp) * 1e9, a_(Xr) * 1e9
        tag = 'fund' if c_ in freqs else ('harm' if c_ in [2 * f for f in freqs]
                                          else 'inter')
        comp_rows.append((c_, ap, ar))
        if ar > 20 or ap > 500:
            print('  %-12s %-12.1f %-12.1f' % ('%.2f %s' % (c_, tag), ap, ar))

    # stable-window slices (t re-zeroed)
    ts = t[m] - t[m][0]
    ys = y_final[m]
    rs = r[m]
    yps = y_pred_full[m]
    eps = e_pred_full[m]
    ets = e_track[m]
    epids = e_pid[m]
    rcs = c_final[m]
    ss = np.full(len(m), np.nan)               # no sensitivity in ILC

    outdir = config.RESULT_DIR
    os.makedirs(outdir, exist_ok=True)

    # ---- export the full-length learned command (plateau best) for reuse
    #      under disturbance (OfflineILC_multiSin_SinDis_verify.py) ----
    np.savez(config.DATA_DIR + '/ilc_cmd_multiSin.npz',
             cmd=c_final, r=r, freqs=freqs, amps=amps, fs=float(FS),
             i_best=int(i_best), n_trials=int(n_tr),
             rms_clean=float(rms_final), gamma_ilc=float(GAMMA),
             f_lp=float(F_LP))
    print('\nexported learned command -> %s/ilc_cmd_multiSin.npz '
          '(full length %d, plateau-best trial %d)' %
          (config.DATA_DIR, len(c_final), i_best))

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(11.5, 10.5))
    ax1.plot(ts, ys * 1e6, 'k', lw=0.5, label='actual y')
    ax1.plot(ts, rcs * 1e6, 'b--', lw=0.3, alpha=0.8,
             label='learned command c')
    ax1.plot(ts, rs * 1e6, '0.7', lw=0.4, alpha=0.6, label='reference r')
    ax1.set_ylabel('position [um]')
    ax1.set_title('Offline P-type ILC (gamma=%.2f, Q=%g Hz zero-phase) on '
                  '6-freq mixed sine %s (stable window)'
                  % (GAMMA, F_LP, '/'.join('%.0f' % f for f in freqs)))
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.plot(ts, ets * 1e9, 'b', lw=0.3)
    ax2.set_ylabel('ILC track err [nm]')
    ax2.grid(alpha=0.3)
    ax3.plot(ts, ets * 1e9, 'm', lw=0.4, label='ILC track err')
    ax3.plot(ts, epids * 1e9, '0.6', lw=0.4, alpha=0.7, label='PID only')
    ax3.set_ylabel('track err [nm]')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(alpha=0.3)
    ax4.semilogy(range(n_tr), hist, 'm', marker='.', ls='-', lw=1.0,
                 label='ILC stable-window RMS')
    ax4.semilogy([i_best], [rms_best], 'ko', ms=8,
                 label='plateau best (%.1f nm)' % rms_best)
    ax4.set_xlabel('trial')
    ax4.set_ylabel('track RMS [nm]')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'OfflineILC_multiSin_verify.png'),
                dpi=150)
    plt.close(fig)
    print('\nfigure saved -> %s/OfflineILC_multiSin_verify.png' % outdir)

    os.makedirs(MAT_DIR, exist_ok=True)
    savemat(os.path.join(MAT_DIR, MAT_FILE),
            dict(r=rs, y=ys, y_pred=yps, e=eps, e_track=ets,
                 e_track_pid=epids, s=ss, r_corr=rcs, t=ts,
                 fs=float(FS), warm_start=float(T_WARM),
                 stable_start=float(st_ / FS),
                 freqs=freqs, amps=amps,
                 gamma=float(GAMMA), n_iter=0, i_sat=float(I_SAT),
                 gamma_ilc=float(GAMMA), f_lp=float(F_LP),
                 n_ilc_trials=int(n_tr),
                 i_ilc_best=int(i_best),
                 ilc_rmse_hist=np.asarray(hist, dtype=float),
                 rms_pid=float(rms_pid), rms_ilc=float(rms_final),
                 rms_ilc_last=float(rms_last)))
    print('saved -> %s/%s (stable window, t re-zeroed at %.2f s)' %
          (MAT_DIR, MAT_FILE, st_ / FS))


if __name__ == '__main__':
    main()
