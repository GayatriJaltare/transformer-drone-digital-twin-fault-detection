"""Data collection, normalization, and windowing for the drone twin."""
import numpy as np
import torch

WINDOW = 32


def collect_pid_data(episodes=600, steps_per_ep=240, noise_std=200,
                     save_path=None):
    """Collect PID-guided flight data with two-target episodes.

    IMPORTANT: noise_std=200 is critical. Higher values (e.g. 800) drown the
    control signal and the twin fails to learn that actions affect dynamics.
    """
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

    env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1,
                     pyb_freq=240, ctrl_freq=48)
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)

    all_s, all_a = [], []
    for ep in range(episodes):
        obs, _ = env.reset(); ctrl.reset()
        t1 = np.random.uniform([-0.7, -0.7, 0.4], [0.7, 0.7, 1.2])
        t2 = np.random.uniform([-0.7, -0.7, 0.4], [0.7, 0.7, 1.2])
        switch = np.random.randint(80, 160)
        ep_s, ep_a = [], []
        for step in range(steps_per_ep):
            state = obs[0]
            target = t1 if step < switch else t2
            action, _, _ = ctrl.computeControlFromState(
                control_timestep=env.CTRL_TIMESTEP, state=state,
                target_pos=target)
            action = np.clip(action + np.random.normal(0, noise_std, 4),
                             0, env.MAX_RPM)
            s12 = np.concatenate([state[0:3], state[7:10],
                                  state[10:13], state[13:16]])
            ep_s.append(s12); ep_a.append(action)
            obs, _, _, _, _ = env.step(action.reshape(1, 4))
        all_s.append(np.array(ep_s)); all_a.append(np.array(ep_a))
        if (ep + 1) % 50 == 0:
            print(f"  episode {ep+1}/{episodes}")

    states, actions = np.array(all_s), np.array(all_a)
    if save_path:
        np.savez(save_path, states=states, actions=actions)
        print(f"Saved {states.shape} to {save_path}")
    return states, actions


def compute_norm_stats(states, actions, save_path=None):
    """Per-dimension normalization stats, computed on training data only."""
    deltas = states[:, 1:] - states[:, :-1]
    stats = dict(
        s_mean=states.reshape(-1, 12).mean(0),
        s_std=states.reshape(-1, 12).std(0) + 1e-6,
        a_mean=actions.reshape(-1, 4).mean(0),
        a_std=actions.reshape(-1, 4).std(0) + 1e-6,
        d_mean=deltas.reshape(-1, 12).mean(0),
        d_std=deltas.reshape(-1, 12).std(0) + 1e-6,
    )
    if save_path:
        np.savez(save_path, **stats)
    return stats


def load_norm_stats(path):
    st = np.load(path)
    return {k: st[k] for k in
            ['s_mean', 's_std', 'a_mean', 'a_std', 'd_mean', 'd_std']}


def make_windows(states, actions, stats, window=WINDOW, stride=8):
    """Build normalized (input, target) windows. Targets are state deltas."""
    s_mean, s_std = stats['s_mean'], stats['s_std']
    a_mean, a_std = stats['a_mean'], stats['a_std']
    d_mean, d_std = stats['d_mean'], stats['d_std']

    xs, ys = [], []
    for ep in range(len(states)):
        s_n = (states[ep] - s_mean) / s_std
        a_n = (actions[ep] - a_mean) / a_std
        d_n = (states[ep, 1:] - states[ep, :-1] - d_mean) / d_std
        x = np.concatenate([s_n[:-1], a_n[:-1]], axis=-1)
        for i in range(0, len(x) - window, stride):
            xs.append(x[i:i+window])
            ys.append(d_n[i:i+window])
    return (torch.tensor(np.array(xs), dtype=torch.float32),
            torch.tensor(np.array(ys), dtype=torch.float32))
