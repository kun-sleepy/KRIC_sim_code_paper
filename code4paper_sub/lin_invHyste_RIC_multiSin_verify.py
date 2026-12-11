# -*- coding: utf-8 -*-
"""lin_invHyste_RIC_multiSin_verify.py -- physics inverse-linearisation +
LINEAR-predictor RIC on the SAME six-frequency mixed-sine trajectory as the
Koopman-RIC verify (ablation: same RIC framework, data predictor replaced by
a plain linear predictor of the inverse-linearised object).

Compensation chain (all physics parameters KNOWN, best case for the ablation):
  1. inverse linearisation: Duffing feedforward + Bouc-Wen hysteresis inverse
     (implicit Fh update) + position-stiffness inverse Ka(x)  -> plant reduced
     to m x'' + c x' + K1 x = ka0*v (linear);
  2. RIC on the LINEAR predictor identified by lin_invHyste_ident.py
     (lin_model.npz, 25 dims: y-delay 16 + r-delay 8 + bias):
       Np=3 roll-out prediction, e_pred = r(k+Np) - y_hat(k+Np),
       LOCAL sensitivity by central difference of the linear predictor,
       gamma=0.65, n_iter=2, Nc=1.

Only the lin_invHyste-RIC method is run here (plus the PID baseline for the
comparison); the figure and the .mat carry the SAME data items as the
Koopman-RIC multiSin verify (s = reused local sensitivity).

Run:  python lin_invHyste_RIC_multiSin_verify.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, '.')
import config
config.PLANT['i_sat'] = 8.0
I_SAT = 8.0

from config import PLANT, DT_CTRL
from controller import get_calibrated_controller
from plant import PlantState, integrate_interval, quantize

from Koopman_RICComp_multiSin_verify import (draw_freqs, build_traj, run_pid)
from lin_invHyste_ident import arx_reg, arx_predict_std

ctrl, _ = get_calibrated_controller()
FS = int(PLANT['fs_ctrl'])

GAMMA = 0.80
N_ITER = 2
Np, Nc = 2, 1
T_WARM = 2.0
T_SKIP = 2.0
ALPHA_LP = np.exp(-2 * np.pi * 100.0 / FS)

MAT_DIR = os.path.join(config.BASE_DIR, 'paper_data')
MAT_FILE = 'lin_invHyste_RIC_multiSin_verify.mat'


def load_lin_model():
    p = np.load(config.MODEL_DIR + '/lin_arx_model.npz')
    return dict(W=p['W'], mean=p['mean'], std=p['std'],
                na=int(p['na']), nb=int(p['nb']))


def load_inv_ff():
    """SEPARATED inverse model identified from the closed-loop multi-
    frequency data by lin_invHyste_ident.py:
      - static centre-line inverse  u_ff(x) = p3 x^3 + p5 x^5;
      - rate-independent hysteresis inverse  sign(dx)*H(|x|),
        H(|x|) = b1|x| + b2 x^2 + b3|x|^3.
    No open-loop experiments, same dataset as the Koopman model."""
    p = np.load(config.MODEL_DIR + '/inv_ff_model.npz')
    return dict(p1=float(p['p1']), p3=float(p['p3']), p5=float(p['p5']),
                b1=float(p['b1']), b2=float(p['b2']), b3=float(p['b3']))

INV = load_inv_ff()


def predict_np_lin(M, y_arr, r_corr, k, Np_):
    """Np-step roll-out of the ARX difference equation (self-fed y).
    The MPC-style disturbance estimate (Zhou 2023 Eq. 10) is NOT applied
    here: on the mixed trajectory the one-step residual is dominated by the
    measurement noise and holding it constant over the horizon biases the
    prediction and destabilises the RIC correction."""
    y_hist = np.array(y_arr, copy=True)
    for j in range(Np_):
        z_raw = arx_reg(y_hist, r_corr, k + j, M['na'], M['nb'])
        zn = np.concatenate([(z_raw - M['mean']) / M['std'], [1.0]])
        y_hist[k + j + 1] = zn @ M['W']
    return float(y_hist[k + Np_])


def sens_lin(M, y_arr, r_corr, k):
    """Local sensitivity d y_hat(k+Np)/d r_corr(k+Nc) by central difference."""
    h = 1e-7
    rp = np.array(r_corr, copy=True)
    rp[k + Nc] += h
    rm = np.array(r_corr, copy=True)
    rm[k + Nc] -= h
    return (predict_np_lin(M, y_arr, rp, k, Np)
            - predict_np_lin(M, y_arr, rm, k, Np)) / (2 * h)


def inv_u_ff(x):
    """Static nonlinearity feedforward (centre-line high-order part)."""
    return INV['p3'] * x ** 3 + INV['p5'] * x ** 5


def inv_u_hyst(x, dx):
    """Rate-independent hysteresis inverse: sign(dx)*H(|x|)."""
    ax = abs(x)
    H = INV['b1'] * ax + INV['b2'] * x ** 2 + INV['b3'] * ax ** 3
    return np.sign(dx) * H


def run_inv_ric(r, M, seed=7):
    """INV closed loop + linear-predictor RIC (gamma=0.65, Np=3, n_iter=2,
    local central-difference sensitivity).  Returns y_true, y_pred1, r_corr,
    s_hist."""
    n = len(r)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    r_corr = r.copy()
    y_arr = np.zeros(n + Np + 2)
    y_true = np.zeros(n)
    y_pred1 = np.full(n, np.nan)
    s_hist = np.full(n, np.nan)
    k0 = max(M['na'], M['nb'])
    n_ramp = min(25, n)
    s = None
    for k in range(n):
        y_true[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        y_arr[k] = ym
        if k0 <= k <= n - 2:
            y_pred1[k + 1] = arx_predict_std(np.array(y_arr, copy=True),
                                             r_corr, k, M, 1)
        # ---- linear-predictor RIC (same settings as the Koopman-RIC) ----
        if k >= k0 and k + Np < n:
            gamma_k = GAMMA * min(1.0, (k - k0 + 1) / n_ramp)
            yb = predict_np_lin(M, y_arr, r_corr, k, Np)
            e_pred = r[k + Np] - yb
            if s is None:
                s = sens_lin(M, y_arr, r_corr, k)
            for _ in range(N_ITER):
                if abs(e_pred) < 1e-11 or abs(s) < 1e-9:
                    break
                delta = np.clip(gamma_k * e_pred / s, -0.6e-3, 0.6e-3)
                r_corr[k + Nc] = np.clip(r_corr[k + Nc] + delta,
                                         -0.6e-3, 0.6e-3)
                ya = predict_np_lin(M, y_arr, r_corr, k, Np)
                e_pred = r[k + Np] - ya
                if 1e-7 < abs(delta) < 2e-4:
                    s_new = (ya - yb) / delta
                    if np.isfinite(s_new) and 0.01 < abs(s_new) < 0.5:
                        s = 0.5 * s + 0.5 * s_new
                yb = ya
        s_hist[k] = s if s is not None else np.nan
        # ---- separated inverse: static feedforward + hysteresis inverse ----
        # (hysteresis sign from the NOISE-FREE reference derivative)
        v = ctrl.step(r_corr[k], ym)
        dr = r_corr[k] - (r_corr[k - 1] if k > 0 else 0.0)
        u = np.clip(v + inv_u_ff(ym) + inv_u_hyst(ym, dr), -I_SAT, I_SAT)
        integrate_interval(st, u)
    return y_true, y_pred1, r_corr, s_hist


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import savemat

    M = load_lin_model()
    freqs = draw_freqs()
    r, t, amps = build_traj(freqs)
    n_w = int(T_WARM * FS)
    st_ = n_w + int(T_SKIP * FS)
    m = np.arange(st_, len(r))
    print('ARX model loaded (na=%d, nb=%d); separated-INV (static centre '
          'line + hysteresis width) + RIC (gamma=%.2f, Np=%d, n_iter=%d)'
          % (M['na'], M['nb'], GAMMA, Np, N_ITER))
    print('6 freqs: %s; peak |r| %.0f um; stable window t>=%.1f s (n=%d)'
          % (' '.join('%.0f' % f for f in freqs),
             np.max(np.abs(r[n_w:])) * 1e6, st_ / FS, len(m)))

    y_ric, y_pred, r_corr, s_hist = run_inv_ric(r, M)
    y_pid = run_pid(r)

    e_pred = y_ric - y_pred
    e_track = r - y_ric
    e_pid = r - y_pid
    print('\n=== INV + linear-predictor RIC on the mixed sine [nm] ===')
    print('  pred RMSE %7.1f | INV-RIC track %7.1f | PID %8.1f'
          % (np.sqrt(np.nanmean(e_pred[m] ** 2)) * 1e9,
             np.sqrt(np.mean(e_track[m] ** 2)) * 1e9,
             np.sqrt(np.mean(e_pid[m] ** 2)) * 1e9))
    s_ok = np.isfinite(s_hist[m])
    print('  sensitivity s: mean %+.4f  std %.4f' %
          (s_hist[m][s_ok].mean(), s_hist[m][s_ok].std()))

    # spectral decomposition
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
    print('\n  component error amplitude [nm]  (PID vs INV-RIC):')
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

    # stable-window slices (t re-zeroed)
    ts = t[m] - t[m][0]
    ys = y_ric[m]
    yps = y_pred[m]
    rs = r[m]
    eps = e_pred[m]
    ets = e_track[m]
    epids = e_pid[m]
    rcs = r_corr[m]
    ss = s_hist[m]

    outdir = config.RESULT_DIR
    os.makedirs(outdir, exist_ok=True)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(11.5, 10.5))
    ax1.plot(ts, ys * 1e6, 'k', lw=0.5, label='actual y')
    ax1.plot(ts, yps * 1e6, 'r--', lw=0.3, alpha=0.8, label='predicted y\'')
    ax1.plot(ts, rs * 1e6, '0.7', lw=0.4, alpha=0.6, label='reference r')
    ax1.set_ylabel('position [um]')
    ax1.set_title('INV + linear-predictor RIC (gamma=%.2f, Np=%d, it=%d) '
                  'on 6-freq mixed sine (stable window)'
                  % (GAMMA, Np, N_ITER))
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(alpha=0.3)
    ax2.plot(ts, eps * 1e9, 'b', lw=0.3)
    ax2.set_ylabel('pred err [nm]')
    ax2.grid(alpha=0.3)
    ax3.plot(ts, ets * 1e9, 'm', lw=0.4, label='INV-RIC track err')
    ax3.plot(ts, epids * 1e9, '0.6', lw=0.4, alpha=0.7, label='PID only')
    ax3.set_ylabel('track err [nm]')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(alpha=0.3)
    ax4.semilogy([r_[0] for r_ in comp_rows], [r_[1] for r_ in comp_rows],
                 color='0.5', marker='.', ls='-', lw=1.0,
                 label='PID err spectrum')
    ax4.semilogy([r_[0] for r_ in comp_rows], [r_[2] for r_ in comp_rows],
                 color='m', marker='.', ls='-', lw=1.0,
                 label='INV-RIC err spectrum')
    ax4.set_xlabel('frequency [Hz]')
    ax4.set_ylabel('error amplitude [nm]')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir,
                             'lin_invHyste_RIC_multiSin_verify.png'), dpi=150)
    plt.close(fig)
    print('\nfigure saved -> %s/lin_invHyste_RIC_multiSin_verify.png' % outdir)

    os.makedirs(MAT_DIR, exist_ok=True)
    savemat(os.path.join(MAT_DIR, MAT_FILE),
            dict(r=rs, y=ys, y_pred=yps, e=eps, e_track=ets,
                 e_track_pid=epids, s=ss, r_corr=rcs, t=ts,
                 fs=float(FS), warm_start=float(T_WARM),
                 stable_start=float(st_ / FS),
                 freqs=freqs, amps=amps,
                 gamma=float(GAMMA), n_iter=int(N_ITER), Np=float(Np), Nc=float(Nc),
                 i_sat=float(I_SAT),
                 inv='centre-line-static + rate-indep-hysteresis',
                 p1=float(INV['p1']), p3=float(INV['p3']), p5=float(INV['p5']),
                 b1=float(INV['b1']), b2=float(INV['b2']), b3=float(INV['b3']),
                 lin_na=int(M['na']), lin_nb=int(M['nb'])))
    print('saved -> %s/%s (stable window, t re-zeroed at %.2f s)' %
          (MAT_DIR, MAT_FILE, st_ / FS))


if __name__ == '__main__':
    main()
