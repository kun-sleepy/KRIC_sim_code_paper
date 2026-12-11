# -*- coding: utf-8 -*-
"""
config.py -- global configuration for the Koopman + KRIC simulation.
"""
import os

# ----------------------------------------------------------------------------
# paths (relative to this file)
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
PAPER_DIR = os.path.join(BASE_DIR, 'paper_data')
for _d in (DATA_DIR, MODEL_DIR, RESULT_DIR, PAPER_DIR):
    os.makedirs(_d, exist_ok=True)

# ----------------------------------------------------------------------------
# plant (Bouc-Wen + position-dependent thrust + Duffing mechanics)
#
# Reference MATLAB model (plant_traj_t):
#   * thrust constant       Ka(x) = ka0 + ka1*x + ka2*x^2   (N/A)
#   * commanded force       Fc = Ka(x)*u
#   * Bouc-Wen (displacement driven)
#                           Fh' = A*v - beta*|v|*Fh - gamma*v*|Fh|
#   * output force          Fa = alpha*Fc + (1-alpha)*Fh
#   * Duffing mechanics     m*x'' = Fa - c*x' - K1*x - K3*x^3
# ----------------------------------------------------------------------------
PLANT = dict(
    # --- mechanics (Duffing) ---
    m=0.35,            # moving mass [kg]
    c=8.1,             # viscous damping [N s/m]
    K1=5.5e4,          # linear stiffness [N/m]  (-> ~63 Hz)
    K3=2.0e10,         # cubic stiffness [N/m^3]
    # --- position-dependent thrust constant Ka(x) ---
    ka0=14.0,          # [N/A] at x = 0
    ka1=0.0,           # [N/(A m)] (symmetric parabola: linear term = 0)
    ka2=1.6e7,         # [N/(A m^2)] -> Ka(+/-0.5 mm) = 18 N/A
    # --- Bouc-Wen hysteresis (displacement driven, scaled by K1 so that the
    #     hysteretic force keeps the magnitude of the force-rate form) ---
    bw_A=5.5e4,        # [N/m]
    bw_beta=5.5e3,     # [1/m]
    bw_gamma=3.3e3,    # [1/m]
    bw_alpha=0.80,     # elastic-force weight: Fa = alpha*Fc + (1-alpha)*Fh
    i_sat=4.0,         # current command limit [A] (u_min / u_max)
    # --- time bases ---
    fs_fine=5e4,       # fine integration rate [Hz] (h = Ts/10, RK4)
    fs_ctrl=5000.0,    # position-loop control rate [Hz] (5 kHz)
)

DT_FINE = 1.0 / PLANT['fs_fine']
DT_CTRL = 1.0 / PLANT['fs_ctrl']

# ----------------------------------------------------------------------------
# measurement
# ----------------------------------------------------------------------------
RES = 10e-9          # position measurement resolution [m] (10 nm)
STROKE = 0.5e-3      # motion stroke limit [+/- 0.5 mm]
RNG_SEED = 20240601  # reproducibility

# ----------------------------------------------------------------------------
# position controller: position-form PID (no low-pass filter)
#
#   e     = r - y
#   P     = Kp*e
#   I     = Ki*Ts*sum_e          (integrator with anti-windup)
#   D     = Kd*(e - e_prev)/Ts
#   u_pid = P + I + D
#   u     = u_pid                   (filter removed)
#   i_cmd = sat(u, +/-i_sat)
#
# Gains and LPF coefficients are the reference values of the MATLAB model.
# ----------------------------------------------------------------------------
CTRL = dict(
    Kp=3.5975e3,       # proportional gain [A/m]
    Ki=2637080.0,      # integral gain [A/(m s)]
    Kd=18.2370,        # derivative gain [A s/m]
    b_lp=(1.0, 0.0, 0.0),            # no filter: pass-through (kept for the API)
    a_lp=(1.0, 0.0, 0.0),
    i_sat=PLANT['i_sat'],            # +-4.0 A
)


# ----------------------------------------------------------------------------
# trajectory library (sine tracking range 0.1-20 Hz, stroke +/-0.5 mm)
# ----------------------------------------------------------------------------
TRAJ = dict(
    t_end=2.0,                     # default test trajectory length [s]
    # amplitude per frequency [m] (stroke +/-0.5 mm, force within the actuator)
    amp_by_freq={
        0.1: 0.50e-3, 0.5: 0.50e-3, 1.0: 0.50e-3, 2.0: 0.50e-3,
        5.0: 0.45e-3, 10.0: 0.35e-3, 15.0: 0.28e-3, 20.0: 0.22e-3,
    },
)


def amp_for_freq(freq):
    """Interpolated amplitude [m] for a tracking frequency in [0.1, 20] Hz."""
    fs = sorted(TRAJ['amp_by_freq'].keys())
    if freq <= fs[0]:
        return TRAJ['amp_by_freq'][fs[0]]
    if freq >= fs[-1]:
        return TRAJ['amp_by_freq'][fs[-1]]
    for a, b in zip(fs[:-1], fs[1:]):
        if a <= freq <= b:
            fa, fb = TRAJ['amp_by_freq'][a], TRAJ['amp_by_freq'][b]
            return fa + (fb - fa) * (freq - a) / (b - a)
    return TRAJ['amp_by_freq'][fs[-1]]
