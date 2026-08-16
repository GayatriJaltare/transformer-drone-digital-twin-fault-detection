"""Fault detection via twin prediction residuals.

PID flies the drone; the twin predicts next-state and the residual
|predicted - actual| is monitored. Abrupt faults (wind, motor) cross a simple
threshold within one control step; gradual faults (mass) are caught by CUSUM.
"""
import numpy as np
import torch
import pybullet as p

WINDOW = 32


def get_client(env):
    """Get the PyBullet client ID (name varies by gym-pybullet-drones version)."""
    for attr in ['CLIENT', 'PYB_CLIENT', 'client', 'pyb_client']:
        if hasattr(env, attr):
            return getattr(env, attr)
    raise AttributeError("Cannot find PyBullet client ID on env")


def monitored_flight(model, stats, fault_type='none', fault_time=1.5,
                     duration=4.0, device="cuda"):
    """Run a PID flight with twin monitoring. Returns (positions, residuals, fault_step)."""
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

    s_mean, s_std = stats['s_mean'], stats['s_std']
    a_mean, a_std = stats['a_mean'], stats['a_std']
    d_mean, d_std = stats['d_mean'], stats['d_std']

    env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1,
                     pyb_freq=240, ctrl_freq=48,
                     initial_xyzs=np.array([[0.0, 0.0, 0.5]]))
    obs, _ = env.reset()
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    target = np.array([0.0, 0.0, 0.5])

    T = int(duration * 48)
    fault_step = int(fault_time * 48)
    positions, residuals = [], []
    hist, prev_s12 = [], None

    for k in range(T):
        state = obs[0]
        s12 = np.concatenate([state[0:3], state[7:10],
                              state[10:13], state[13:16]])

        if k == fault_step and fault_type != 'none':
            cid = get_client(env)
            if fault_type == 'mass':
                p.changeDynamics(env.DRONE_IDS[0], -1, mass=0.027 * 1.30,
                                 physicsClientId=cid)
            elif fault_type == 'motor':
                p.changeDynamics(env.DRONE_IDS[0], 0, mass=0.001,
                                 physicsClientId=cid)

        if fault_type == 'wind' and k >= fault_step:
            p.applyExternalForce(env.DRONE_IDS[0], -1, [0.15, 0.0, 0.0],
                                 [0, 0, 0], p.WORLD_FRAME,
                                 physicsClientId=get_client(env))
        if fault_type == 'motor' and k >= fault_step:
            p.applyExternalForce(env.DRONE_IDS[0], -1, [0.0, 0.0, -0.08],
                                 [0.02, 0.02, 0.0], p.LINK_FRAME,
                                 physicsClientId=get_client(env))

        action_pid, _, _ = ctrl.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP, state=state, target_pos=target)

        s_n = (s12 - s_mean) / s_std
        a_n = (action_pid - a_mean) / a_std
        hist.append(np.concatenate([s_n, a_n]))

        if prev_s12 is not None and len(hist) >= 2:
            x = torch.tensor(np.array(hist[-WINDOW:]), dtype=torch.float32,
                             device=device).unsqueeze(0)
            with torch.no_grad():
                d_n_pred = model(x)[0, -1].cpu().numpy()
            delta_pred = d_n_pred * d_std + d_mean
            delta_actual = s12 - prev_s12
            residual = np.abs(delta_pred - delta_actual)
        else:
            residual = np.zeros(12)

        prev_s12 = s12.copy()
        positions.append(s12[0:3])
        residuals.append(residual)
        obs, _, _, _, _ = env.step(action_pid.reshape(1, 4))

    return np.array(positions), np.array(residuals), fault_step


def detect_threshold(res_mag, fault_step, threshold):
    """Single-timestep threshold detector. Returns detection step or -1."""
    for i in range(fault_step, len(res_mag)):
        if res_mag[i] > threshold:
            return i
    return -1


def detect_cusum(res_mag, fault_step, baseline, drift_frac=0.3, thresh_mult=5.0):
    """CUSUM detector for slow parametric drift. Returns detection step or -1."""
    cusum = 0
    cusum_threshold = thresh_mult * baseline
    for i in range(fault_step, len(res_mag)):
        cusum = max(0, cusum + (res_mag[i] - baseline - drift_frac * baseline))
        if cusum > cusum_threshold:
            return i
    return -1
