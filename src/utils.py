"""Shared utility functions."""
import numpy as np
import torch


def to_tensor(v, device="cuda"):
    return torch.tensor(v, dtype=torch.float32, device=device)


def rollout_error(model, states, actions, stats, ep=5, horizon=50,
                  window=32, device="cuda"):
    """Open-loop rollout: feed real actions, compare imagined vs real trajectory.

    Returns per-step position error array (len horizon+1).
    """
    s_mean, s_std = stats['s_mean'], stats['s_std']
    a_mean, a_std = stats['a_mean'], stats['a_std']
    d_mean, d_std = stats['d_mean'], stats['d_std']

    S_true, A_true = states[ep], actions[ep]
    s = S_true[0].copy()
    hist, traj = [], [s.copy()]
    for t in range(horizon):
        s_n = (s - s_mean) / s_std
        a_n = (A_true[t] - a_mean) / a_std
        hist.append(np.concatenate([s_n, a_n]))
        x = torch.tensor(np.array(hist[-window:]), dtype=torch.float32,
                         device=device).unsqueeze(0)
        with torch.no_grad():
            d_n = model(x)[0, -1].cpu().numpy()
        s = s + (d_n * d_std + d_mean)
        traj.append(s.copy())
    traj = np.array(traj)
    return np.linalg.norm(traj[:, 0:3] - S_true[:horizon+1, 0:3], axis=1)
