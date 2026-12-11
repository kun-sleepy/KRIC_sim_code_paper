# -*- coding: utf-8 -*-
"""lin_invHyste_ident.py -- CLOSED-LOOP MULTI-FREQUENCY identification of a
SEPARATED inverse model (no open-loop experiments, SAME dataset as the
Koopman training: closed-loop 1/5/11/15/20 Hz, 0.5 mm, 20 um dither).

Run:  python lin_invHyste_ident.py
"""
import sys
import time
import numpy as np

sys.path.insert(0, '.')
import config
config.PLANT['i_sat'] = 8.0
I_SAT = 8.0

from config import PLANT
from controller import get_calibrated_controller
from plant import PlantState, integrate_interval, quantize

FS = int(PLANT['fs_ctrl'])
NA, NB = 16, 8
RIDGE = 1e-3
FREQS = (1.0, 5.0, 11.0, 15.0, 20.0)
AMP = 0.5e-3
T_SEG = 2.5
N_BIN = 80

ctrl, _ = get_calibrated_controller()


# ---------------------------------------------------------------------------
# 1. closed-loop data (same recipe as koopman_data) with u recorded
# ---------------------------------------------------------------------------
def collect_closed_multi(f, t_end=T_SEG, amp=AMP, sigma=20e-6, seed=7):
    """Closed-loop segment with the SAME recipe as koopman_ric_core.collect_seg
    (reference + 200 Hz LP-white dither), also recording u."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, t_end, 1.0 / FS)
    r = amp * np.sin(2 * np.pi * f * t)
    b_sm = np.exp(-2 * np.pi * 200 / FS)
    n_ = len(r)
    delta = np.zeros(n_)
    acc = 0.0
    for k in range(n_):
        acc = b_sm * acc + (1 - b_sm) * rng.normal(0, sigma)
        delta[k] = acc
    r_app = r + delta
    ctrl.reset()
    st = PlantState()
    rng2 = np.random.default_rng(seed + int(f * 10))
    y = np.zeros(n_)
    u = np.zeros(n_)
    lim = ctrl.i_sat
    for k in range(n_):
        y[k] = st.x
        ym = quantize(quantize(st.x) + rng2.normal(0.0, 40e-9))
        u[k] = np.clip(ctrl.step(r_app[k], ym), -lim, lim)
        integrate_interval(st, u[k])
    return r_app, y, u


# ---------------------------------------------------------------------------
# 2. multi-frequency centre line + loop half-width -> separated inverse
# ---------------------------------------------------------------------------
def _stroke_curves(y, u):
    """Per segment: x-bin median u on the rising (v>0) and falling (v<0)
    strokes, plus the bin centres.  Returns (xc, u_up, u_dn)."""
    from scipy.signal import savgol_filter
    v = savgol_filter(y, 101, 3, deriv=1, delta=1.0 / FS)
    rising = v > 0.0
    xb = np.linspace(y.min(), y.max(), N_BIN + 1)
    xc = 0.5 * (xb[:-1] + xb[1:])
    u_up = np.full(N_BIN, np.nan)
    u_dn = np.full(N_BIN, np.nan)
    for i in range(N_BIN):
        m_ = (y >= xb[i]) & (y < xb[i + 1])
        if m_.sum() > 10:
            u_up[i] = np.median(u[m_ & rising])
            u_dn[i] = np.median(u[m_ & ~rising])
    return xc, u_up, u_dn


def identify_inverse(segs):
    """JOINT multi-frequency fit of the static inverse (centre line) and of
    the hysteresis half-width H(|x|).  Returns dict(p1,p3,p5,b1,b2,b3)."""
    Xc, Uc, Hc, Wc = [], [], [], []      # centre-line data (weight = n)
    Xh, Hh = [], []                       # |x|-domain half-width data
    for f, r, y, u in segs:
        xc, u_up, u_dn = _stroke_curves(y, u)
        ok = np.isfinite(u_up) & np.isfinite(u_dn)
        Xc.append(xc[ok])
        Uc.append(0.5 * (u_up[ok] + u_dn[ok]))
        Wc.append(np.full(ok.sum(), 1.0))
        Hc.append(0.5 * (u_up[ok] - u_dn[ok]))
        Xh.append(np.abs(xc[ok]))
        Hh.append(0.5 * np.abs(u_up[ok] - u_dn[ok]))
    xc = np.concatenate(Xc)
    uc = np.concatenate(Uc)
    hc = np.concatenate(Hc)
    xh = np.concatenate(Xh)
    hh = np.concatenate(Hh)
    # M1: static centre line, odd polynomial (joint, multi-frequency)
    X1 = np.stack([xc, xc ** 3, xc ** 5], 1)
    p, *_ = np.linalg.lstsq(X1, uc, rcond=None)
    rms1 = np.sqrt(np.mean((uc - X1 @ p) ** 2))
    # M2: hysteresis half-width vs |x|, polynomial in |x|
    X2 = np.stack([xh, xh ** 2, np.abs(xh) ** 3], 1)
    b, *_ = np.linalg.lstsq(X2, hh, rcond=None)
    rms2 = np.sqrt(np.mean((hh - X2 @ b) ** 2))
    print('[M1] static inverse (multi-freq centre line): p1=%.4e p3=%.3e '
          'p5=%.2e  rms=%.4f A' % (p[0], p[1], p[2], rms1))
    print('[M2] hysteresis half-width: b1=%.4e b2=%.3e b3=%.2e  rms=%.4f A'
          % (b[0], b[1], b[2], rms2))
    return dict(p1=float(p[0]), p3=float(p[1]), p5=float(p[2]),
                b1=float(b[0]), b2=float(b[1]), b3=float(b[2]))


def inv_u_ff(x):
    """Static nonlinearity feedforward (high-order part of u_ss(x))."""
    return INV['p3'] * x ** 3 + INV['p5'] * x ** 5


def inv_u_hyst(x, dx):
    """Rate-independent hysteresis inverse: sign(dx)*H(|x|)."""
    ax = abs(x)
    H = INV['b1'] * ax + INV['b2'] * x ** 2 + INV['b3'] * ax ** 3
    return np.sign(dx) * H


INV = {}


# ---------------------------------------------------------------------------
# 3. inverse-linearised closed loop + ARX identification
# ---------------------------------------------------------------------------
def collect_inv_seg(f, t_end=T_SEG, sigma=20e-6, seed=7):
    """Closed loop with the separated inverse:
        u = v + u_ff(x) + sign(dx)*H(|x|);  r has the LP-white dither."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, t_end, 1.0 / FS)
    r = AMP * np.sin(2 * np.pi * f * t)
    b_sm = np.exp(-2 * np.pi * 200 / FS)
    n_ = len(r)
    delta = np.zeros(n_)
    acc = 0.0
    for k in range(n_):
        acc = b_sm * acc + (1 - b_sm) * rng.normal(0, sigma)
        delta[k] = acc
    r_app = r + delta
    ctrl.reset()
    st = PlantState()
    rng2 = np.random.default_rng(seed + int(f * 10))
    y = np.zeros(n_)
    for k in range(n_):
        y[k] = st.x
        ym = quantize(quantize(st.x) + rng2.normal(0.0, 40e-9))
        v = ctrl.step(r_app[k], ym)
        # hysteresis sign from the REFERENCE derivative (noise-free; x_dot ~
        # r_dot under good tracking), avoiding the noisy sign(measured dx)
        dr = r_app[k] - (r_app[k - 1] if k > 0 else 0.0)
        u = np.clip(v + inv_u_ff(ym) + inv_u_hyst(ym, dr), -I_SAT, I_SAT)
        integrate_interval(st, u)
    return r_app, y


def arx_reg(y, r, k, na, nb):
    return np.concatenate([y[k - na + 1:k + 1][::-1],
                           r[k - nb + 1:k + 1][::-1], [1.0]])


def arx_predict_std(y_hist, r_arr, k, M, n_pred):
    na, nb = M['na'], M['nb']
    yh = np.array(y_hist, copy=True)
    for j in range(n_pred):
        kk = k + j
        z_raw = arx_reg(yh, r_arr, kk, na, nb)
        zn = np.concatenate([(z_raw - M['mean']) / M['std'], [1.0]])
        yh[kk + 1] = zn @ M['W']
    return yh[k + n_pred]


def one_step_rmse(M, y, r):
    na, nb = M['na'], M['nb']
    n = len(y)
    K = np.arange(max(na, nb) - 1, n - 1)
    X = np.stack([arx_reg(y, r, k, na, nb) for k in K], 0)
    Phi = np.hstack([(X - M['mean']) / M['std'], np.ones((len(K), 1))])
    yh = Phi @ M['W']
    return 1e9 * np.sqrt(np.mean((yh - y[K + 1]) ** 2))


def rollout_rmse(M, y, r, n_pred):
    na, nb = M['na'], M['nb']
    n = len(y)
    n_init = max(na, nb)
    K = np.arange(n_init, n - n_pred - 1)
    errs = []
    for k in K:
        dhat = y[k] - arx_predict_std(np.array(y, copy=True), r, k - 1, M, 1)
        yh = np.array(y, copy=True)
        for j in range(n_pred):
            kk = k + j
            z_raw = arx_reg(yh, r, kk, na, nb)
            zn = np.concatenate([(z_raw - M['mean']) / M['std'], [1.0]])
            yh[kk + 1] = zn @ M['W'] + dhat
        errs.append(y[k + n_pred] - yh[k + n_pred])
    return 1e9 * np.sqrt(np.mean(np.asarray(errs) ** 2))


def main():
    t0 = time.time()

    # ---- Step 1: closed-loop multi-frequency data (same as Koopman) ----
    print('Step 1. closed-loop data at 1/5/11/15/20 Hz, 0.5 mm, 20 um '
          'dither (same recipe as koopman_data) ...')
    segs = []
    for f in FREQS:
        r, y, u = collect_closed_multi(f)
        segs.append((f, r, y, u))
        print('   %4.1f Hz : |y|max %.0f um, |u|max %.2f A'
              % (f, np.max(np.abs(y)) * 1e6, np.max(np.abs(u))))

    # ---- Step 2: separated inverse (static centre line + hysteresis) ----
    print('\nStep 2. multi-frequency separated inverse ...')
    INV.update(identify_inverse(segs))

    # ---- Step 3: inverse-linearised closed loop + ARX ----
    print('\nStep 3. INV (separated inverse) closed loop at 1..20 Hz ...')
    inv_segs = []
    for f in FREQS:
        ra, yy = collect_inv_seg(f)
        inv_segs.append((f, ra, yy))
        print('   %4.1f Hz collected' % (f))
    Xs, Ys = [], []
    for f, ra, yy in inv_segs:
        n = len(yy)
        K = np.arange(max(NA, NB) - 1, n - 1)
        Xs.append(np.stack([arx_reg(yy, ra, k, NA, NB) for k in K], 0))
        Ys.append(yy[K + 1])
    X = np.vstack(Xs)
    Y = np.concatenate(Ys)
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-12] = 1.0
    Phi = np.hstack([(X - mean) / std, np.ones((X.shape[0], 1))])
    W = np.linalg.solve(Phi.T @ Phi + RIDGE * np.eye(Phi.shape[1]), Phi.T @ Y)
    print('ARX fitted (na=%d, nb=%d, n=%d)' % (NA, NB, X.shape[0]))

    M = dict(W=W, mean=mean, std=std, na=NA, nb=NB)
    print('\none-step ARX prediction RMSE [nm] (oracle):')
    vals = []
    for f, ra, yy in inv_segs:
        v = one_step_rmse(M, yy, ra)
        vals.append(v)
        print('  %4.1f Hz : %8.1f nm' % (f, v))
    print('  mean   : %8.1f nm' % np.mean(vals))
    print('Np=3 roll-out RMSE with disturbance estimate [nm]:')
    vals3 = []
    for f, ra, yy in inv_segs:
        v = rollout_rmse(M, yy, ra, 3)
        vals3.append(v)
        print('  %4.1f Hz : %8.1f nm' % (f, v))
    print('  mean   : %8.1f nm' % np.mean(vals3))

    # ---- save ----
    np.savez(config.MODEL_DIR + '/inv_ff_model.npz',
             p1=INV['p1'], p3=INV['p3'], p5=INV['p5'],
             b1=INV['b1'], b2=INV['b2'], b3=INV['b3'], fs=FS)
    np.savez(config.MODEL_DIR + '/lin_arx_model.npz',
             W=W, mean=mean, std=std, na=NA, nb=NB, fs=FS)
    print('\nsaved -> %s/inv_ff_model.npz, %s/lin_arx_model.npz (%.1f s)'
          % (config.MODEL_DIR, config.MODEL_DIR, time.time() - t0))


if __name__ == '__main__':
    main()
