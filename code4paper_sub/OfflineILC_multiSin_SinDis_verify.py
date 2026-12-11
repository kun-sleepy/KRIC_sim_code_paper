# -*- coding: utf-8 -*-
"""OfflineILC_multiSin_SinDis_verify.py -- deployment of the FIXED
offline-learned ILC command under a PERIODIC MIXED-SINE FORCE DISTURBANCE
(performance-degradation test of ILC against real-time disturbance).
Run:  python OfflineILC_multiSin_SinDis_verify.py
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

from Koopman_RICComp_multiSin_SinDis_verify import (draw_freqs, build_traj,
                                                    run_pid, make_sin_dist,
                                                    FREQS_DIST, DIST_AMP_TOT,
                                                    FS, T_WARM, T_SKIP)

ctrl, _ = get_calibrated_controller()

MAT_DIR = os.path.join(config.BASE_DIR, 'paper_data')
MAT_FILE = 'OfflineILC_multiSin_SinDis_verify.mat'
NPZ_FILE = config.DATA_DIR + '/ilc_cmd_multiSin.npz'


def run_deploy(cmd, dist=None, seed=7):
    """One closed-loop run tracking the FIXED command cmd [m], optionally
    under the force disturbance dist [N] (same length; None -> none)."""
    n = len(cmd)
    if dist is None:
        dist = np.zeros(n)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    y = np.zeros(n)
    for k in range(n):
        y[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        u = np.clip(ctrl.step(cmd[k], ym), -I_SAT, I_SAT)
        integrate_interval(st, u, dist=dist[k])
    return y


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import savemat

    # ---- load the learned command (must match this trajectory) ----
    p = np.load(NPZ_FILE)
    cmd = np.asarray(p['cmd'], dtype=float)
    freqs = draw_freqs()
    r, t, amps = build_traj(freqs)
    assert len(cmd) == len(r), 'learned command length mismatch'
    assert np.array_equal(freqs, np.asarray(p['freqs'])), 'freqs mismatch'
    rms_clean_learn = float(p['rms_clean'])
    gamma_ilc = float(p['gamma_ilc'])
    f_lp = float(p['f_lp'])
    n_tr = int(p['n_trials'])
    i_best = int(p['i_best'])
    n_w = int(T_WARM * FS)
    st_ = n_w + int(T_SKIP * FS)
    m = np.arange(st_, len(r))
    print('ILC command loaded (%s): plateau-best trial %d, clean track '
          '%.1f nm, gamma %.2f, Q %g Hz; 6 freqs %s'
          % (NPZ_FILE, i_best, rms_clean_learn, gamma_ilc, f_lp,
             ' '.join('%.0f' % f for f in freqs)))
    print('trajectory: peak |r| %.0f um; stable window t>=%.1f s (n=%d)'
          % (np.max(np.abs(r[n_w:])) * 1e6, st_ / FS, len(m)))

    # ---- 1. clean redeployment of the fixed learned command ----
    y_cl = run_deploy(cmd, dist=None, seed=7)
    e_cl = r - y_cl
    rms_cl = np.sqrt(np.mean(e_cl[m] ** 2)) * 1e9
    print('\n=== clean redeployment of learned c*: %.1f nm '
          '(learned %.1f nm) ===' % (rms_cl, rms_clean_learn))

    # ---- 2. deployment under the shared 7/20 Hz sine disturbance ----
    dist = make_sin_dist(len(r))
    nf = len(FREQS_DIST)
    print('sine disturbance: %s (%.2f N each, total peak %.2f N, zero '
          'phase)' % ('/'.join('%.0f Hz' % f for f in FREQS_DIST),
                      DIST_AMP_TOT / nf, DIST_AMP_TOT))
    y_dis = run_deploy(cmd, dist=dist, seed=7)
    e_dis = r - y_dis
    rms_dis = np.sqrt(np.mean(e_dis[m] ** 2)) * 1e9

    # ---- 3. PID baseline under the same disturbance (family seed 5) ----
    y_pid = run_pid(r, dist=dist)
    e_pid = r - y_pid
    rms_pid = np.sqrt(np.mean(e_pid[m] ** 2)) * 1e9

    deg = np.sqrt(max(rms_dis ** 2 - rms_cl ** 2, 0.0))   # quadrature add-on
    print('\n=== ILC c* under sine disturbance [nm] (stable window '
          't>=%.1f s, n=%d) ===' % (st_ / FS, len(m)))
    print('  clean redeploy %7.1f | ILC+dist %7.1f | quadrature add %6.1f | '
          'PID+dist %8.1f' % (rms_cl, rms_dis, deg, rms_pid))
    print('  degradation factor: %.3f x  (%.1f %% hold)' %
          (rms_dis / rms_cl, 100.0 * rms_cl / rms_dis))

    # spectral decomposition (fundamentals + disturbance tones)
    def comp_table(seg, tag):
        fs = FS
        N = len(seg)
        X = np.fft.rfft(seg)
        cand = set(freqs.tolist())
        for i, fi in enumerate(freqs):
            cand.add(2 * fi)
            for j, fj in enumerate(freqs):
                if j > i:
                    cand.add(fi + fj)
                    cand.add(abs(fi - fj))
        for fd in FREQS_DIST:
            cand.add(fd)
        rows = []
        for c_ in sorted(c for c in cand if 0.5 <= c <= 30.0):
            a = 2.0 * np.abs(X[int(round(c_ * N / fs))]) / N * 1e9
            if c_ in FREQS_DIST:
                t_ = 'dist'
            elif c_ in freqs:
                t_ = 'fund'
            elif c_ in [2 * f for f in freqs]:
                t_ = 'harm'
            else:
                t_ = 'inter'
            rows.append((c_, t_, a))
        return rows

    rows_cl = comp_table(e_cl[m], 'clean')
    rows_dis = comp_table(e_dis[m], 'dist')
    rows_pid = comp_table(e_pid[m], 'pid')
    print('\n  component error amplitude [nm]  (PID / ILC-clean / ILC+dist):')
    for (c_, t_, a0), (_c, _t, a1), (_p, _q, a2) in zip(rows_cl, rows_dis,
                                                        rows_pid):
        if a2 > 20 or a0 > 20:
            print('  %-12s %-10.1f %-12.1f %-10.1f'
                  % ('%.2f %s' % (c_, t_), a2, a0, a1))

    # stable-window slices (t re-zeroed)
    ts = t[m] - t[m][0]
    rs = r[m]
    ys_dis = y_dis[m]
    ys_cl = y_cl[m]
    cs = cmd[m]
    ets_dis = e_dis[m]
    ets_cl = e_cl[m]
    epids = e_pid[m]
    ds = dist[m]
    ss = np.full(len(m), np.nan)
    yps = np.full(len(m), np.nan)
    eps = np.full(len(m), np.nan)

    outdir = config.RESULT_DIR
    os.makedirs(outdir, exist_ok=True)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(11.5, 10.5))
    ax1.plot(ts, ys_dis * 1e6, 'k', lw=0.5, label='actual y (+dist)')
    ax1.plot(ts, cs * 1e6, 'b--', lw=0.3, alpha=0.8, label='learned cmd c*')
    ax1.plot(ts, rs * 1e6, '0.7', lw=0.4, alpha=0.6, label='reference r')
    ax1.set_ylabel('position [um]')
    ax1.set_title('Offline ILC c* (fixed, no re-learning) under %s %.2f N '
                  'each sine dist, 6-freq mixed sine (stable window)'
                  % ('/'.join('%.0f Hz' % f for f in FREQS_DIST),
                     DIST_AMP_TOT / nf))
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.plot(ts, ets_dis * 1e9, 'b', lw=0.3)
    ax2.set_ylabel('ILC+dist track err [nm]')
    ax2.grid(alpha=0.3)
    ax3.plot(ts, ets_dis * 1e9, 'r', lw=0.4, label='ILC c* + dist')
    ax3.plot(ts, ets_cl * 1e9, 'm', lw=0.4, alpha=0.8, label='ILC c* clean')
    ax3.plot(ts, epids * 1e9, '0.6', lw=0.4, alpha=0.7, label='PID only')
    ax3.set_ylabel('track err [nm]')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(alpha=0.3)
    ax4.semilogy([r_[0] for r_ in rows_pid], [r_[2] for r_ in rows_pid],
                 color='0.5', marker='.', ls='-', lw=1.0,
                 label='PID err spectrum')
    ax4.semilogy([r_[0] for r_ in rows_cl], [r_[2] for r_ in rows_cl],
                 color='m', marker='.', ls='-', lw=1.0,
                 label='ILC c* clean')
    ax4.semilogy([r_[0] for r_ in rows_dis], [r_[2] for r_ in rows_dis],
                 color='r', marker='.', ls='-', lw=1.0,
                 label='ILC c* + dist')
    ax4.set_xlabel('frequency [Hz]')
    ax4.set_ylabel('error amplitude [nm]')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir,
                             'OfflineILC_multiSin_SinDis_verify.png'),
                dpi=150)
    plt.close(fig)
    print('\nfigure saved -> %s/OfflineILC_multiSin_SinDis_verify.png'
          % outdir)

    os.makedirs(MAT_DIR, exist_ok=True)
    savemat(os.path.join(MAT_DIR, MAT_FILE),
            dict(r=rs, y=ys_dis, y_pred=yps, e=eps, e_track=ets_dis,
                 e_track_clean=ets_cl, e_track_pid=epids, s=ss,
                 r_corr=cs, t=ts,
                 fs=float(FS), warm_start=float(T_WARM),
                 stable_start=float(st_ / FS),
                 freqs=freqs, amps=amps,
                 gamma=0.0, n_iter=0, i_sat=float(I_SAT),
                 gamma_ilc=float(gamma_ilc), f_lp=float(f_lp),
                 n_ilc_trials=int(n_tr), i_ilc_best=int(i_best),
                 rms_ilc_clean_learn=float(rms_clean_learn),
                 rms_ilc_clean_deploy=float(rms_cl),
                 rms_ilc_dis=float(rms_dis),
                 rms_pid_dis=float(rms_pid),
                 deg_quadrature=float(deg),
                 deg_factor=float(rms_dis / rms_cl),
                 dist=ds, dist_freqs=np.array(FREQS_DIST),
                 dist_amp_total=float(DIST_AMP_TOT),
                 dist_amp_each=float(DIST_AMP_TOT / nf)))
    print('saved -> %s/%s (stable window, t re-zeroed at %.2f s, '
          'dist sliced)' % (MAT_DIR, MAT_FILE, st_ / FS))


if __name__ == '__main__':
    main()
