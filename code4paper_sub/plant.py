# -*- coding: utf-8 -*-
"""plant.py -- plant and closed-loop simulation (ideal actuator).

The actuator is a commanded-force source: the current loop of the reference
model is removed, so the command u [A] produces the force Ka(x)*u without any
inner lag.  The anti-noise low-pass filter is removed from the controller, so
the force command is passed through unchanged.

  * position-dependent thrust  Ka(x) = ka0 + ka1*x + ka2*x^2
  * command force              Fc = Ka(x)*u
  * Bouc-Wen hysteresis        Fh' = A*v - beta*|v|*Fh - gamma*v*|Fh|
                               (displacement driven: with a zero-order-hold
                               command the force rate dFc/dt does not exist)
  * output force               Fa = alpha*Fc + (1-alpha)*Fh
  * Duffing mechanics          m*x'' = Fa - c*x' - K1*x - K3*x^3

Position loop (5 kHz): position-form PID, derivative as a backward difference,
no filter, command saturated to +/- i_sat.  Only the quantized position is
measured.
"""
import numpy as np

import config
from config import DT_CTRL, DT_FINE, PLANT, RES


class PlantState(object):
    __slots__ = ('i', 'Fh', 'v', 'x')

    def __init__(self, i=0.0, Fh=0.0, v=0.0, x=0.0):
        self.i = i        # commanded current [A] (mirrors the command, no lag)
        self.Fh = Fh      # Bouc-Wen hysteresis force [N]
        self.v = v        # velocity [m/s]
        self.x = x        # position [m]


def _plant_params():
    p = PLANT
    return (p['m'], p['c'], p['K1'], p['K3'],
            p['ka0'], p['ka1'], p['ka2'],
            p['bw_A'], p['bw_beta'], p['bw_gamma'], p['bw_alpha'])


def _force(st, u, dist):
    """Total output force [N] for the commanded current u."""
    p = _plant_params()
    ka0, ka1, ka2, alpha = p[4], p[5], p[6], p[10]
    Ka = ka0 + ka1 * st.x + ka2 * st.x * st.x
    return alpha * Ka * u + (1.0 - alpha) * st.Fh + dist


def output_force(st):
    """Actual actuator output force Fa = alpha*Fc + (1-alpha)*Fh [N]."""
    return _force(st, st.i, 0.0)


def integrate_interval(st, i_cmd, dt=DT_CTRL, dist=0.0):
    """Integrate the plant over one control interval with fixed-step RK4."""
    p = _plant_params()
    m, c, K1, K3, ka0, ka1, ka2, A, beta, gamma, alpha = p
    n_sub = max(1, int(round(dt / DT_FINE)))
    h = dt / n_sub
    h6 = h / 6.0
    u = i_cmd
    d = dist
    Fh0, v0, x0 = st.Fh, st.v, st.x
    for _ in range(n_sub):
        # ---- stage k1 ----
        Ka = ka0 + ka1 * x0 + ka2 * x0 * x0
        Fa = alpha * Ka * u + (1.0 - alpha) * Fh0 + d
        k1 = (A * v0 - beta * abs(v0) * Fh0 - gamma * v0 * abs(Fh0),
              (Fa - c * v0 - K1 * x0 - K3 * x0 * x0 * x0) / m, v0)
        # ---- stage k2 ----
        yF = Fh0 + 0.5 * h * k1[0]
        yv = v0 + 0.5 * h * k1[1]
        yx = x0 + 0.5 * h * k1[2]
        Ka = ka0 + ka1 * yx + ka2 * yx * yx
        Fa = alpha * Ka * u + (1.0 - alpha) * yF + d
        k2 = (A * yv - beta * abs(yv) * yF - gamma * yv * abs(yF),
              (Fa - c * yv - K1 * yx - K3 * yx * yx * yx) / m, yv)
        # ---- stage k3 ----
        yF = Fh0 + 0.5 * h * k2[0]
        yv = v0 + 0.5 * h * k2[1]
        yx = x0 + 0.5 * h * k2[2]
        Ka = ka0 + ka1 * yx + ka2 * yx * yx
        Fa = alpha * Ka * u + (1.0 - alpha) * yF + d
        k3 = (A * yv - beta * abs(yv) * yF - gamma * yv * abs(yF),
              (Fa - c * yv - K1 * yx - K3 * yx * yx * yx) / m, yv)
        # ---- stage k4 ----
        yF = Fh0 + h * k3[0]
        yv = v0 + h * k3[1]
        yx = x0 + h * k3[2]
        Ka = ka0 + ka1 * yx + ka2 * yx * yx
        Fa = alpha * Ka * u + (1.0 - alpha) * yF + d
        k4 = (A * yv - beta * abs(yv) * yF - gamma * yv * abs(yF),
              (Fa - c * yv - K1 * yx - K3 * yx * yx * yx) / m, yv)
        # ---- update ----
        Fh0 += h6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        v0 += h6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        x0 += h6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    st.Fh, st.v, st.x = Fh0, v0, x0
    st.i = u
    return st


def quantize(x):
    """10 nm position quantization."""
    return round(x / RES) * RES


def run_closed_loop(r, controller, u_ff=None, plant_state=None, compensator=None,
                    skip=None, dist=None):
    """Simulate the closed loop at fs_ctrl = 5 kHz.

    Returns t, r, y_true, y_meas, u_pid, u_ff, u_cmd, i, v, F, z.
    """
    N = len(r)
    if u_ff is None:
        u_ff = np.zeros(N)
    if dist is None:
        dist = np.zeros(N)
    controller.reset()
    st = plant_state if plant_state is not None else PlantState()
    y_true = np.zeros(N)
    y_meas = np.zeros(N)
    u_pid = np.zeros(N)
    u_ff_arr = np.zeros(N)
    u_cmd = np.zeros(N)
    i_arr = np.zeros(N)
    v_arr = np.zeros(N)
    F_arr = np.zeros(N)
    z_arr = np.zeros(N)
    for k in range(N):
        y_true[k] = st.x
        y_meas[k] = quantize(st.x)
        up = controller.step(r[k], y_meas[k])
        u_pid[k] = up
        u_ff_arr[k] = u_ff[k]
        u_cmd[k] = np.clip(up + u_ff[k], -PLANT['i_sat'], PLANT['i_sat'])
        integrate_interval(st, u_cmd[k], dist=dist[k])
        i_arr[k] = st.i
        v_arr[k] = st.v
        z_arr[k] = st.Fh
        F_arr[k] = output_force(st)
        if compensator is not None and k < N - 1:
            u_ff[k + 1] = compensator.compute_next(k, r, y_meas, u_ff)
    res = dict(t=np.arange(N) * DT_CTRL,
               r=r, y_true=y_true, y_meas=y_meas,
               u_pid=u_pid, u_ff=u_ff_arr, u_cmd=u_cmd,
               i=i_arr, v=v_arr, F=F_arr, z=z_arr)
    if skip:
        res = {kk: vv[skip:] for kk, vv in res.items()}
    return res


def default_trajectory(freq, amp=None, t_end=None, phase=0.0, fs=config.PLANT['fs_ctrl']):
    """Single sine reference [m]."""
    if t_end is None:
        t_end = config.TRAJ['t_end']
    if amp is None:
        amp = config.amp_for_freq(freq)
    t = np.arange(0, t_end, 1.0 / fs)
    return t, amp * np.sin(2 * np.pi * freq * t + phase)


def measure_ff_impulse(controller, u_step=1.0, n_lag=2000, fs=config.PLANT['fs_ctrl']):
    """Closed-loop feedforward impulse response [mm/A] (first difference of the
    step response of y w.r.t. u_ff, with the PID rejecting it)."""
    t = np.arange(0, 1.0, 1.0 / fs)
    u_ff = np.zeros_like(t)
    k0 = int(0.1 * fs)
    u_ff[k0:] = u_step
    res = run_closed_loop(np.zeros_like(t), controller, u_ff=u_ff)
    y = res['y_true'] * 1e3
    h = np.diff(y[k0 - 1:]) / u_step
    return np.asarray(h[:n_lag], dtype=float)
