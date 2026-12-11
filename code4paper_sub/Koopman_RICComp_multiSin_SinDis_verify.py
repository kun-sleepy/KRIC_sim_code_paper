# -*- coding: utf-8 -*-
"""Koopman_RICComp_multiSin_SinDis_verify.py -- Koopman prediction + RIC
compensation on the SIX-frequency mixed-sine trajectory under a PERIODIC
MIXED-SINE FORCE DISTURBANCE applied directly to the MOVER (robustness /
performance-holding test).

Outputs:
  * component error amplitudes for PID vs RIC under the 7/20 Hz disturbance;
  * figure  results/Koopman_RICComp_multiSin_SinDis_verify.png  (4 panels);
  * Koopman_RICComp_multiSin_SinDis_verify.mat -> paper_data (same items as
    the clean verify + the applied dist slice and its metadata).

Run:  python Koopman_RICComp_multiSin_SinDis_verify.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, '.')
import config
config.PLANT['i_sat'] = 8.0
I_SAT = 8.0

from config import PLANT
from controller import get_calibrated_controller
from plant import PlantState, integrate_interval, quantize
from koopman_ric_core import (DY, DR, FS, feat_at, predict_np_fast,
                              sens)

ctrl, _ = get_calibrated_controller()

GAMMA = 0.90
N_ITER = 2
Np, Nc = 2, 1
T_WARM = 2.0                                   # 1 Hz warm-up [s]
T_MIX = 8.0                                    # mixed-sine duration [s]
T_SKIP = 2.0                                   # mixed-segment transient to skip
SEED_F = 37                                    # frequency-draw seed
N_FREQ = 6                                     # number of mixed components
STROKE = 0.5e-3                                # +-0.5 mm stroke limit

# --- periodic mixed-sine force disturbance (configurable tones) -----------
FREQS_DIST = (10.0, 22.0)                       # disturbance frequencies [Hz]
DIST_AMP_TOT = 0.6                             # combined peak amplitude [N]
DIST_PHASE = (0.0, 0.0)                        # zero initial phases (determ.)

MAT_DIR = os.path.join(config.BASE_DIR, 'paper_data')
MAT_FILE = 'Koopman_RICComp_multiSin_SinDis_verify.mat'


def draw_freqs():
    rng = np.random.default_rng(SEED_F)
    return np.sort(rng.choice(np.arange(1, 21), N_FREQ, replace=False))


def build_traj(freqs):
    """Warm-up (1 Hz) + 6-frequency mixed sine.  The mixture amplitudes are
    rescaled so that the ACTUAL peak of the mixed segment equals STROKE
    (+-0.5 mm), i.e. the stroke is fully utilised.  Random (seeded) phases.
    Returns r, t, amps."""
    rng = np.random.default_rng(SEED_F + 1)
    phi0 = rng.uniform(0, 2 * np.pi, N_FREQ)
    a_raw = np.array([config.amp_for_freq(f) for f in freqs])
    n_w = int(T_WARM * FS)
    n_m = int(T_MIX * FS)
    n = n_w + n_m
    t = np.arange(n) / FS
    r = np.empty(n)
    r[:n_w] = STROKE * np.sin(2 * np.pi * 1.0 * t[:n_w])    # 1 Hz warm-up
    tm = t[n_w:] - T_WARM
    rm0 = np.zeros(n_m)
    for a, f, p in zip(a_raw, freqs, phi0):
        rm0 += a * np.sin(2 * np.pi * f * tm + p)
    c = min(STROKE / np.max(np.abs(rm0)), 5.0)             # peak -> +-0.5 mm
    amps = a_raw * c
    r[n_w:] = c * rm0
    return r, t, amps


def make_sin_dist(n):
    """Shared periodic mixed-sine load disturbance [N], applied DIRECTLY to
    the mover (additive force in the dynamics equation).  Equal amplitude
    per tone (DIST_AMP_TOT/len(FREQS_DIST)), zero initial phases -> the SAME
    realisation for every member of the SinDis-verify family."""
    t = np.arange(n) / FS
    nf = len(FREQS_DIST)
    d = np.zeros(n)
    for a_share, f_, p_ in zip(np.full(nf, DIST_AMP_TOT / nf),
                               FREQS_DIST, DIST_PHASE):
        d += a_share * np.sin(2 * np.pi * f_ * t + p_)
    return d


def load_model():
    p = np.load(config.MODEL_DIR + '/koopman_model.npz')
    return dict(W=p['W'], mean=p['mean'], std=p['std'],
                Dy=int(p['Dy']), Dr=int(p['Dr']))


def one_step_predict(M, y_arr, r, k):
    z = feat_at(y_arr, r, k)
    zn = np.concatenate([(z - M['mean']) / M['std'], [1.0]])
    return float(zn @ M['W'])


def run_ric(r, M, seed=7, dist=None):
    n = len(r)
    if dist is None:
        dist = np.zeros(n)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    r_corr = r.copy()
    y_arr = np.zeros(n + Np + 2)
    y_true = np.zeros(n)
    y_pred1 = np.full(n, np.nan)
    s_hist = np.full(n, np.nan)
    k0 = max(DY, DR)
    n_ramp = min(25, n)
    s = None
    for k in range(n):
        y_true[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        y_arr[k] = ym
        if k0 <= k <= n - 2:
            y_pred1[k + 1] = one_step_predict(M, y_arr, r_corr, k)
        if k >= k0 and k + Np < n:
            gamma_k = GAMMA * min(1.0, (k - k0 + 1) / n_ramp)
            work = np.array(y_arr, copy=True)
            yb = predict_np_fast(M, work, r_corr, k, Np)
            s = sens(M, work, r_corr, k, Np, Nc)
            e_pred = r[k + Np] - yb
            for _ in range(N_ITER):
                if abs(e_pred) < 1e-11 or abs(s) < 1e-9:
                    break
                delta = np.clip(gamma_k * e_pred / s, -0.6e-3, 0.6e-3)
                r_corr[k + Nc] = np.clip(r_corr[k + Nc] + delta,
                                         -0.6e-3, 0.6e-3)
                ya = predict_np_fast(M, np.array(work, copy=True),
                                     r_corr, k, Np)
                e_pred = r[k + Np] - ya
                yb = ya
        s_hist[k] = s if s is not None else np.nan
        u = np.clip(ctrl.step(r_corr[k], ym), -I_SAT, I_SAT)
        integrate_interval(st, u, dist=dist[k])
    return y_true, y_pred1, r_corr, s_hist


def run_pid(r, seed=5, dist=None):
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


def amp_at(seg, f):
    """Sinusoidal amplitude [m] of bin f in a segment (steady part)."""
    N = len(seg)
    X = np.fft.rfft(seg)
    return 2.0 * np.abs(X[int(round(f * N / FS))]) / N


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import savemat

    M = load_model()
    freqs = draw_freqs()
    r, t, amps = build_traj(freqs)
    n_w = int(T_WARM * FS)
    print('model loaded; 6 random frequencies (seed %d): %s' %
          (SEED_F, ' '.join('%.0f' % f for f in freqs)))
    print('amplitudes [um]: %s (peak-rescaled to +-%.0f um)' %
          (' '.join('%.0f' % (a * 1e6) for a in amps), STROKE * 1e6))
    print('trajectory: %.1f s 1 Hz warm-up + %.1f s mixed, '
          'mixed peak |r| %.0f um' % (T_WARM, T_MIX,
                                      np.max(np.abs(r[n_w:])) * 1e6))
    dist = make_sin_dist(len(r))
    nf = len(FREQS_DIST)
    print('sine disturbance: %s (%.2f N each, total peak %.2f N, zero '
          'phase)' % ('/'.join('%.0f Hz' % f for f in FREQS_DIST),
                      DIST_AMP_TOT / nf, DIST_AMP_TOT))

    y_ric, y_pred, r_corr, s_hist = run_ric(r, M, dist=dist)   # RIC + dist
    y_ric0 = run_ric(r, M)[0]                                  # RIC clean
    y_pid = run_pid(r, dist=dist)                              # PID + dist
    y_pid0 = run_pid(r)                                        # PID clean

    e_pred = y_ric - y_pred
    e_track = r - y_ric
    e_pid = r - y_pid
    e_track0 = r - y_ric0
    e_pid0 = r - y_pid0
    # ---- stable window: skip the warm-up AND the mixed-segment transient ----
    st = n_w + int(T_SKIP * FS)
    m = np.arange(st, len(r))
    print('\n=== mixed-sine RIC under 7/20 Hz sine disturbance [nm] '
          '(stable window t>=%.1f s, n=%d) ===' % (st / FS, len(m)))
    print('  pred RMSE %7.1f | RIC track %7.1f | PID %8.1f'
          % (np.sqrt(np.nanmean(e_pred[m] ** 2)) * 1e9,
             np.sqrt(np.mean(e_track[m] ** 2)) * 1e9,
             np.sqrt(np.mean(e_pid[m] ** 2)) * 1e9))
    s_ok = np.isfinite(s_hist[m])
    print('  sensitivity s: mean %+.4f  std %.4f' %
          (s_hist[m][s_ok].mean(), s_hist[m][s_ok].std()))
    # ---- before/after disturbance: RIC AND PID closed loop ----
    rms_ric0 = np.sqrt(np.mean(e_track0[m] ** 2)) * 1e9
    rms_pid0 = np.sqrt(np.mean(e_pid0[m] ** 2)) * 1e9
    rms_ric1 = np.sqrt(np.mean(e_track[m] ** 2)) * 1e9
    rms_pid1 = np.sqrt(np.mean(e_pid[m] ** 2)) * 1e9
    print('\n=== closed-loop tracking before/after disturbance [nm] '
          '(stable window) ===')
    print('  %-14s %10s %10s %10s' % ('', 'clean', '+dist', 'ratio'))
    print('  %-14s %10.1f %10.1f %10.2f'
          % ('Koopman-RIC', rms_ric0, rms_ric1, rms_ric1 / rms_ric0))
    print('  %-14s %10.1f %10.1f %10.2f'
          % ('PID', rms_pid0, rms_pid1, rms_pid1 / rms_pid0))

    # spectral decomposition of the tracking error (fundamentals + top
    # intermodulation bins + the disturbance tones 7/20 Hz of the window)
    seg_r = e_track[m]
    seg_p = e_pid[m]
    fs = FS
    N = len(seg_r)
    Xr = np.fft.rfft(seg_r)
    Xp = np.fft.rfft(seg_p)
    f_ax = np.fft.rfftfreq(N, 1 / fs)
    cand = set(freqs.tolist())
    for i, fi in enumerate(freqs):
        cand.add(2 * fi)
        for j, fj in enumerate(freqs):
            if j > i:
                cand.add(fi + fj)
                cand.add(abs(fi - fj))
    for fd in FREQS_DIST:                      # disturbance tones
        cand.add(fd)
    cand = sorted(c for c in cand if 0.5 <= c <= 30.0)
    print('\n  component error amplitude [nm]  (PID vs RIC, disturbed):')
    print('  %-12s %-12s %-12s' % ('freq [Hz]', 'PID', 'RIC'))
    comp_rows = []
    for c in cand:
        def a_(X):
            return 2.0 * np.abs(X[int(round(c * N / fs))]) / N
        ap, ar = a_(Xp) * 1e9, a_(Xr) * 1e9
        if c in FREQS_DIST:
            tag = 'dist'
        elif c in freqs:
            tag = 'fund'
        elif c in [2 * f for f in freqs]:
            tag = 'harm'
        else:
            tag = 'inter'
        comp_rows.append((c, ap, ar))
        if ar > 20 or ap > 500:
            print('  %-12s %-12.1f %-12.1f' % ('%.2f %s' % (c, tag), ap, ar))

    # ---- slice to the stable window and re-zero the time axis ----
    ts = t[m] - t[m][0]                          # relative time, t=0 at st
    ys = y_ric[m]
    yps = y_pred[m]
    rs = r[m]
    eps = e_pred[m]
    ets = e_track[m]
    ets0 = e_track0[m]
    epids = e_pid[m]
    epids0 = e_pid0[m]
    ss = s_hist[m]
    rcs = r_corr[m]
    ds = dist[m]                             # stable-window slice
    d_full = dist                            # full time-domain disturbance [N]

    # figures
    outdir = config.RESULT_DIR
    os.makedirs(outdir, exist_ok=True)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(11.5, 10.5))
    ax1.plot(ts, ys * 1e6, 'k', lw=0.5, label='actual y')
    ax1.plot(ts, yps * 1e6, 'r--', lw=0.3, alpha=0.8, label='predicted y\'')
    ax1.plot(ts, rs * 1e6, '0.7', lw=0.4, alpha=0.6, label='reference r')
    ax1.set_ylabel('position [um]')
    ax1.set_title('Koopman pred + RIC on 6-frequency mixed sine %s '
                  '(stable window, peak %.0f um, %s %.2f N each dist)'
                  % ('/'.join('%.0f' % f for f in freqs),
                     np.max(np.abs(rs)) * 1e6,
                     '/'.join('%.0f Hz' % f for f in FREQS_DIST),
                     DIST_AMP_TOT / nf))
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.plot(ts, eps * 1e9, 'b', lw=0.3)
    ax2.set_ylabel('pred err [nm]')
    ax2.grid(alpha=0.3)
    ax3.plot(ts, ets * 1e9, 'm', lw=0.4, label='RIC track err (+dist)')
    ax3.plot(ts, ets0 * 1e9, 'm--', lw=0.3, alpha=0.5, label='RIC clean')
    ax3.plot(ts, epids * 1e9, '0.5', lw=0.4, alpha=0.7,
             label='PID only (+dist)')
    ax3.plot(ts, epids0 * 1e9, '0.7', lw=0.3, alpha=0.5, label='PID clean')
    ax3.set_ylabel('track err [nm]')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(alpha=0.3)
    ax4.semilogy([r_[0] for r_ in comp_rows], [r_[1] for r_ in comp_rows],
                 color='0.5', marker='.', ls='-', lw=1.0,
                 label='PID err spectrum')
    ax4.semilogy([r_[0] for r_ in comp_rows], [r_[2] for r_ in comp_rows],
                 color='m', marker='.', ls='-', lw=1.0,
                 label='RIC err spectrum')
    ax4.set_xlabel('frequency [Hz]')
    ax4.set_ylabel('error amplitude [nm]')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir,
                             'Koopman_RICComp_multiSin_SinDis_verify.png'),
                dpi=150)
    plt.close(fig)
    print('\nfigure saved -> %s/Koopman_RICComp_multiSin_SinDis_verify.png'
          % outdir)

    os.makedirs(MAT_DIR, exist_ok=True)
    savemat(os.path.join(MAT_DIR, MAT_FILE),
            dict(r=rs, y=ys, y_pred=yps, e=eps, e_track=ets,
                 e_track_clean=ets0, e_track_pid=epids,
                 e_track_pid_clean=epids0, s=ss, r_corr=rcs, t=ts,
                 fs=float(FS), warm_start=float(T_WARM),
                 stable_start=float(st / FS),
                 freqs=freqs, amps=amps,
                 gamma=float(GAMMA), n_iter=int(N_ITER), Np=float(Np), Nc=float(Nc),
                 i_sat=float(I_SAT),
                 dist=ds, dist_full=d_full,
                 t_full=np.arange(len(d_full), dtype=float) / FS,
                 dist_freqs=np.array(FREQS_DIST),
                 dist_amp_total=float(DIST_AMP_TOT),
                 dist_amp_each=float(DIST_AMP_TOT / nf),
                 dist_phase=np.array(DIST_PHASE),
                 rms_ric_clean=float(rms_ric0), rms_ric_dis=float(rms_ric1),
                 rms_pid_clean=float(rms_pid0), rms_pid_dis=float(rms_pid1)))
    print('saved -> %s/%s (stable window, t re-zeroed at %.2f s, '
          'dist sliced + dist_full time-domain)' % (MAT_DIR, MAT_FILE,
                                                    st / FS))


if __name__ == '__main__':
    main()
