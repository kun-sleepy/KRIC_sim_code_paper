# -*- coding: utf-8 -*-
"""controller.py -- position-form PID without an anti-noise low-pass filter.

    e     = r - y
    P     = Kp*e
    I     = Ki*Ts*sum_e                 (anti-windup on the command limit)
    D     = Kd*(e - e_prev)/Ts
    u_pid = P + I + D
    u     = sat(u_pid, +/- i_sat)

"""
import numpy as np

import config
from config import CTRL, DT_CTRL, PLANT


class PositionController(object):
    def __init__(self, Kp, Ki, Kd, b_lp=None, a_lp=None, i_sat=None):
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        # kept for interface compatibility; the filter is not implemented
        self.b_lp = tuple(CTRL['b_lp']) if b_lp is None else tuple(b_lp)
        self.a_lp = tuple(CTRL['a_lp']) if a_lp is None else tuple(a_lp)
        self.i_sat = PLANT['i_sat'] if i_sat is None else float(i_sat)
        self.Ts = DT_CTRL
        self.reset()

    def reset(self):
        self.sum_e = 0.0      # integrator state (accumulated error)
        self.e_prev = 0.0     # e(k-1)

    def step(self, r, y):
        e = r - y
        u_pid = self.Kp * e + self.Ki * self.Ts * self.sum_e \
            + self.Kd * (e - self.e_prev) / self.Ts
        if not ((u_pid > self.i_sat and e > 0.0) or
                (u_pid < -self.i_sat and e < 0.0)):
            self.sum_e += e
        self.e_prev = e
        return float(np.clip(u_pid, -self.i_sat, self.i_sat))


# ----------------------------------------------------------------------------
# loop analysis of the ideal (no filter, no current loop) position loop
# ----------------------------------------------------------------------------
def _L(Kp, Ki, Kd, w):
    m, c, K1 = PLANT['m'], PLANT['c'], PLANT['K1']
    Ka = PLANT['ka0']
    s = 1j * w
    return Ka * (Kd * s ** 2 + Kp * s + Ki) / (s * (m * s ** 2 + c * s + K1))


def _T(Kp, Ki, Kd, w):
    m, c, K1 = PLANT['m'], PLANT['c'], PLANT['K1']
    Ka = PLANT['ka0']
    s = 1j * w
    num = Ka * (Kd * s ** 2 + Kp * s + Ki)
    den = s * (m * s ** 2 + c * s + K1) + num
    return num / den


def _solve(fun, target, lo, hi, n=2000):
    """Log-grid scan followed by bisection on the last crossing."""
    w = np.logspace(np.log10(lo), np.log10(hi), n)
    g = fun(w) - target
    idx = np.where(np.sign(g[:-1]) * np.sign(g[1:]) <= 0)[0]
    if idx.size == 0:
        return np.nan
    i = idx[-1]
    a, b = w[i], w[i + 1]
    for _ in range(60):
        mid = 0.5 * (a + b)
        if (fun(np.array([mid]))[0] - target) * g[i] <= 0:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)


def open_loop_crossover(Kp=None, Ki=None, Kd=None, *_):
    Kp = CTRL['Kp'] if Kp is None else Kp
    Ki = CTRL['Ki'] if Ki is None else Ki
    Kd = CTRL['Kd'] if Kd is None else Kd
    w = _solve(lambda x: np.abs(_L(Kp, Ki, Kd, x)), 1.0, 1.0, 1e5)
    return float(w / 2.0 / np.pi)


def phase_margin(Kp=None, Ki=None, Kd=None, *_):
    Kp = CTRL['Kp'] if Kp is None else Kp
    Ki = CTRL['Ki'] if Ki is None else Ki
    Kd = CTRL['Kd'] if Kd is None else Kd
    wc = 2.0 * np.pi * open_loop_crossover(Kp, Ki, Kd)
    if not np.isfinite(wc):
        return np.nan
    ph = np.angle(_L(Kp, Ki, Kd, np.array([wc]))[0]) * 180.0 / np.pi
    pm = (180.0 + ph) % 360.0
    return float(pm - 360.0 if pm > 180.0 else pm)


def closed_loop_bandwidth(Kp=None, Ki=None, Kd=None, *_):
    Kp = CTRL['Kp'] if Kp is None else Kp
    Ki = CTRL['Ki'] if Ki is None else Ki
    Kd = CTRL['Kd'] if Kd is None else Kd
    w = _solve(lambda x: np.abs(_T(Kp, Ki, Kd, x)), 1.0 / np.sqrt(2.0), 1.0, 1e5)
    return float(w / 2.0 / np.pi)


def report_controller(Kp=None, Ki=None, Kd=None, verbose=False):
    Kp = CTRL['Kp'] if Kp is None else Kp
    Ki = CTRL['Ki'] if Ki is None else Ki
    Kd = CTRL['Kd'] if Kd is None else Kd
    f_gc = open_loop_crossover(Kp, Ki, Kd)
    pm = phase_margin(Kp, Ki, Kd)
    bw = closed_loop_bandwidth(Kp, Ki, Kd)
    if verbose:
        print('[controller] Kp=%.4g  Ki=%.4g  Kd=%.4g  (no filter)' % (Kp, Ki, Kd))
        print('[controller] crossover %.1f Hz   phase margin %.1f deg   '
              'closed-loop -3 dB %.1f Hz' % (f_gc, pm, bw))
    return dict(Kp=Kp, Ki=Ki, Kd=Kd, b_lp=CTRL['b_lp'], a_lp=CTRL['a_lp'],
                f_gc=f_gc, pm=pm, bw=bw)


def get_calibrated_controller(use_cache=False):
    """PositionController built from the reference gains."""
    g = report_controller()
    ctrl = PositionController(g['Kp'], g['Ki'], g['Kd'], g['b_lp'], g['a_lp'])
    return ctrl, g
