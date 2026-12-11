# -*- coding: utf-8 -*-
"""koopman_ric_core.py -- shared core of the Koopman-RIC pipeline.

  data_collect.py   -> closed-loop identification segments (npz)
  Koopman_ident.py  -> fit the causal Koopman predictor (npz)
  Koopman_RICComp_* -> RIC on the six-frequency mixed-sine trajectory

Lifting dictionary (42 regressors plus a bias column):

  * 16 output-delay samples          y(k) .. y(k-15)
  *  8 reference-delay samples       r(k) .. r(k-7)
  *  4 trigonometric + 2 polynomial output observables
                                     sin/cos(y/sigma_1), sin/cos(y/sigma_2),
                                     y^2, y^3
  *  4 trigonometric reference observables
  *  8 state-modulated reference delays
                                     r(k-j) * (y(k)/A0)^2,  j = 0..7

The last block makes the input channel depend on the operating point: the
position-dependent thrust of the actuator enters the command as a gain, and the
modulation factor is evaluated on the lifted sample, so the partial derivative
with respect to the decision sample does not depend on that sample.

Predictor:  y_hat(k+1) = w' [(phi(k) - mean) / std ; 1]
Sensitivity: exact partial derivative of the roll-out with respect to the
decision sample r(k+Nc), with the lifted history frozen.
"""
import numpy as np

import config
from config import PLANT
from controller import get_calibrated_controller
from plant import PlantState, integrate_interval, quantize

FS = int(PLANT['fs_ctrl'])
RIDGE = 1e-3
SCALES = (0.3e-3, 1.0e-3)
DY, DR = 16, 8
A0 = 0.5e-3            # half stroke; normalises the channel modulation
N_MOD = DR             # one modulated copy per reference delay

ctrl, _ = get_calibrated_controller()


# ----------------------------------------------------------------------------
# data collection (closed loop, reference + low-pass white dither)
# ----------------------------------------------------------------------------
def collect_seg(f, t_end=2.5, sigma=20e-6, seed=7):
    """Closed-loop segment r = sine(f) + low-pass white dither.  Returns (r_app, y)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, t_end, 1.0 / FS)
    r = config.amp_for_freq(f) * np.sin(2 * np.pi * f * t)
    n_ = len(r)
    b_sm = np.exp(-2 * np.pi * 200 / FS)
    delta = np.zeros(n_)
    acc = 0.0
    for k in range(n_):
        acc = b_sm * acc + (1 - b_sm) * rng.normal(0, sigma)
        delta[k] = acc
    r_app = r + delta
    ctrl.reset()
    rng2 = np.random.default_rng(seed + int(f * 10))
    st = PlantState()
    y = np.zeros(n_)
    for k in range(n_):
        y[k] = st.x
        ym = quantize(quantize(st.x) + rng2.normal(0.0, 40e-9))
        u = np.clip(ctrl.step(r_app[k], ym), -PLANT['i_sat'], PLANT['i_sat'])
        integrate_interval(st, u)
    return r_app, y


# ----------------------------------------------------------------------------
# feature map and its derivative
# ----------------------------------------------------------------------------
def feat_at(y, r, k):
    cols = [y[k - j] for j in range(DY)]
    cols += [r[k - j] for j in range(DR)]
    y0 = y[k]
    for ss in SCALES:
        cols += [np.sin(y0 / ss), np.cos(y0 / ss)]
    cols += [y0 * y0, y0 * y0 * y0]
    r0 = r[k]
    for ss in SCALES:
        cols += [np.sin(r0 / ss), np.cos(r0 / ss)]
    g = (y0 / A0) ** 2
    cols += [r[k - j] * g for j in range(DR)]
    return np.array(cols)


def n_feat():
    return DY + DR + 4 + 2 + 4 + N_MOD


def dfeat_dr(y, r, k, iota=0):
    """d phi(k) / d r(k-iota) with the lifted history held fixed."""
    d = np.zeros(n_feat())
    d[DY + iota] = 1.0                       # reference delay line
    if iota == 0:                            # trigonometric reference block
        r0 = r[k]
        i = DY + DR + 4 + 2
        for ss in SCALES:
            d[i] = np.cos(r0 / ss) / ss
            d[i + 1] = -np.sin(r0 / ss) / ss
            i += 2
    g = (y[k] / A0) ** 2                     # state-modulated block
    d[DY + DR + 4 + 2 + 4 + iota] = g
    return d


def sens(M, y_arr, r_arr, k, Np, Nc):
    """d y_hat(k+Np) / d r(k+Nc): exact derivative of the model roll-out.

    The derivative is taken at the lifted point of step k+Np-1, which carries
    r(k+Nc) in its delay line at tap iota = Np-1-Nc.  Because that tap is the
    only occurrence of the decision sample and the modulation factor of that
    step depends on earlier samples only, the value does not depend on the
    decision itself.
    """
    n = k + Np - 1
    d = dfeat_dr(y_arr, r_arr, n, Np - 1 - Nc)
    return float(np.dot(M['W'][:d.size] / M['std'], d))


sens_local = sens      # name used by the frozen rollout scripts


# ----------------------------------------------------------------------------
# prediction
# ----------------------------------------------------------------------------
def predict_np_fast(M, y_arr, r_arr, k, Np):
    """Causal Np-step roll-out; y_arr must have length >= k+Np+1."""
    for j in range(Np):
        z = feat_at(y_arr, r_arr, k + j)
        zn = np.concatenate([(z - M['mean']) / M['std'], [1.0]])
        y_arr[k + j + 1] = float(zn @ M['W'])
    return y_arr[k + Np]


def one_step_rmse(M, yt, r, skip=0.4):
    """One-step prediction RMSE [nm] on a clean trajectory."""
    n = len(yt)
    k0 = max(M['Dy'], M['Dr']) - 1
    Z = np.stack([feat_at(yt, r, k) for k in range(k0, n - 1)], axis=0)
    Zn = np.hstack([(Z - M['mean']) / M['std'], np.ones((Z.shape[0], 1))])
    yh = Zn @ M['W']
    err = yh - yt[k0 + 1:k0 + 1 + len(yh)]
    ks = np.arange(k0, k0 + len(yh))
    m = ks >= skip * FS
    return 1e9 * np.sqrt(np.mean(err[m] ** 2))


# ----------------------------------------------------------------------------
# RIC loop
# ----------------------------------------------------------------------------
def run_loop(r, M=None, gamma=0.90, Np=2, Nc=1, n_iter=2, seed=3, dist=None,
             cap=0.6e-3):
    """Closed loop with RIC reference compensation.  M=None -> plain PID."""
    n = len(r)
    rng = np.random.default_rng(seed)
    ctrl.reset()
    st = PlantState()
    if dist is None:
        dist = np.zeros(n)
    r_corr = r.copy()
    y_arr = np.zeros(n + Np + 2)
    y_true = np.zeros(n)
    k0 = max(DY, DR)
    for k in range(n):
        y_true[k] = st.x
        ym = quantize(quantize(st.x) + rng.normal(0.0, 40e-9))
        y_arr[k] = ym
        if M is not None and k >= k0 and k + Np < n:
            work = np.array(y_arr, copy=True)
            yh = predict_np_fast(M, work, r_corr, k, Np)
            s = sens(M, work, r_corr, k, Np, Nc)
            for _ in range(n_iter):
                e_pred = r[k + Np] - yh
                if abs(e_pred) < 1e-11 or abs(s) < 1e-9:
                    break
                r_corr[k + Nc] = np.clip(r_corr[k + Nc]
                                         + gamma * e_pred / s, -cap, cap)
                yh = predict_np_fast(M, np.array(work, copy=True),
                                     r_corr, k, Np)
        u = np.clip(ctrl.step(r_corr[k], ym), -PLANT['i_sat'], PLANT['i_sat'])
        integrate_interval(st, u, dist=dist[k])
    return y_true


def rms_nm(e):
    return 1e9 * np.sqrt(np.mean(e ** 2))
