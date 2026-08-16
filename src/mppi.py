"""MPPI controller using the drone twin as its dynamics model.

NOTE: Settings are LOCKED to the values that produced the best tracking
result (0.75 m mean error). Model exploitation limits sustained tracking --
see docs/model_exploitation.md.
"""
import torch
import numpy as np

WINDOW = 32


def build_mppi(model, stats, device="cuda"):
    """Return (MPPI class, twin_rollout fn) bound to a trained model + stats."""
    to_t = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
    S_M, S_S = to_t(stats['s_mean']), to_t(stats['s_std'])
    A_M, A_S = to_t(stats['a_mean']), to_t(stats['a_std'])
    D_M, D_S = to_t(stats['d_mean']), to_t(stats['d_std'])

    @torch.no_grad()
    def twin_rollout(s0, plans, hover_rpm=14468.0):
        K, H, _ = plans.shape
        s = to_t(s0).expand(K, -1).clone()
        hover_a = torch.full((K, 4), hover_rpm, device=device)
        s_n0 = (s - S_M) / S_S
        a_n0 = (hover_a - A_M) / A_S
        tok0 = torch.cat([s_n0, a_n0], dim=-1)
        seq = [tok0.clone() for _ in range(WINDOW)]
        traj = []
        for t in range(H):
            s_n = (s - S_M) / S_S
            a_n = (plans[:, t] - A_M) / A_S
            seq.append(torch.cat([s_n, a_n], dim=-1))
            x = torch.stack(seq[-WINDOW:], dim=1)
            d_n = model(x)[:, -1]
            s = s + d_n * D_S + D_M
            traj.append(s)
        return torch.stack(traj, dim=1)

    class MPPI:
        def __init__(self, horizon=15, num_samples=1500, sigma=400.0,
                     temperature=0.8, hover_rpm=14468.0, max_rpm=21702.0):
            self.H, self.K = horizon, num_samples
            self.sigma, self.temp = sigma, temperature
            self.max_rpm, self.hover_rpm = max_rpm, hover_rpm
            self.mean_plan = torch.full((horizon, 4),
                                        hover_rpm * 1.02, device=device)

        def cost(self, traj, targets):
            wpos = torch.tensor([2.0, 2.0, 3.0], device=device)
            pos_err = (wpos * (traj[:, :, 0:3] - targets.unsqueeze(0))**2).sum(-1)
            vel_pen = 0.03 * (traj[:, :, 6:9]**2).sum(-1)
            tilt_pen = 0.2 * (traj[:, :, 3:5]**2).sum(-1)
            box_hi = torch.tensor([1.2, 1.2, 1.6], device=device)
            oob = 5.0 * torch.relu(traj[:, :, 0:3].abs() - box_hi).sum(-1)
            oob += 5.0 * torch.relu(0.25 - traj[:, :, 2])
            return (pos_err + vel_pen + tilt_pen + oob).sum(-1)

        def act(self, state, targets):
            noise = torch.randn(self.K, self.H, 4, device=device) * self.sigma
            plans = (self.mean_plan.unsqueeze(0) + noise).clamp(0, self.max_rpm)
            traj = twin_rollout(state, plans, self.hover_rpm)
            c = self.cost(traj, targets)
            w = torch.softmax(-(c - c.min()) / self.temp, dim=0)
            self.mean_plan = (w[:, None, None] * plans).sum(0)
            action = self.mean_plan[0].cpu().numpy()
            self.mean_plan = torch.roll(self.mean_plan, -1, dims=0)
            self.mean_plan[-1] = self.mean_plan[-2]
            return action

    return MPPI, twin_rollout
