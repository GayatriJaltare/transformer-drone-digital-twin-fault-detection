#!/usr/bin/env python3
"""
train_on_ulg.py — Train a DroneTwin from real PX4 flight logs (.ulg)

End-to-end script: parse .ulg → extract (state, action) → window → train → save checkpoint.

Usage:
    # Single log file:
    python examples/train_on_ulg.py --logs flight1.ulg --output checkpoints/my_twin.pt

    # Multiple log files (recommended — more data = better twin):
    python examples/train_on_ulg.py --logs flight1.ulg flight2.ulg flight3.ulg --output checkpoints/my_twin.pt

    # With custom drone profile:
    python examples/train_on_ulg.py --logs *.ulg --profile configs/drone_profiles/my_drone.yaml --output checkpoints/my_twin.pt

    # Quick test with pyulog's sample file:
    pip install pyulog
    python -c "import pyulog; print(pyulog.__file__)"   # find pyulog location
    # copy sample.ulg from pyulog's test directory, then:
    python examples/train_on_ulg.py --logs sample.ulg --output checkpoints/test_twin.pt

Requirements:
    pip install pyulog torch numpy pyyaml
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ─── Add project root to path ───────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ═══════════════════════════════════════════════════════════════════════
# STEP 1: Parse .ulg files into (state₁₂, action₄) arrays
# ═══════════════════════════════════════════════════════════════════════

def parse_ulg(ulg_path, resample_hz=48, rpm_max=21702, pwm_range=(1000, 2000)):
    """
    Parse a single PX4 .ulg flight log into twin-compatible arrays.

    Args:
        ulg_path:     Path to the .ulg file
        resample_hz:  Target sample rate (must match training config)
        rpm_max:      Maximum motor RPM (for PWM→RPM conversion)
        pwm_range:    (min_pwm, max_pwm) in microseconds

    Returns:
        states:  (T, 12) array — [x,y,z, roll,pitch,yaw, vx,vy,vz, p,q,r]
        actions: (T, 4)  array — [rpm_0, rpm_1, rpm_2, rpm_3]
    """
    try:
        from pyulog import ULog
    except ImportError:
        print("ERROR: pyulog not installed. Run: pip install pyulog")
        sys.exit(1)

    print(f"  Parsing: {ulg_path}")
    ulog = ULog(ulg_path)

    # ── List available topics (helps debugging) ──
    available = [d.name for d in ulog.data_list]

    # ── Position + velocity ──
    # Try multiple topic names (varies by PX4 version)
    pos_topic = None
    for name in ['vehicle_local_position', 'vehicle_local_position_groundtruth']:
        if name in available:
            pos_topic = name
            break
    if pos_topic is None:
        print(f"    WARNING: No position topic found in {ulg_path}. Available: {available}")
        return None, None

    pos = ulog.get_dataset(pos_topic)
    t_pos = pos.data['timestamp'] / 1e6
    x = pos.data['x']
    y = pos.data['y']
    z = -pos.data['z']  # NED → ENU (flip z)

    # velocity — check if 'vx' exists directly
    if 'vx' in pos.data:
        vx, vy, vz = pos.data['vx'], pos.data['vy'], -pos.data['vz']
    else:
        # derive velocity from position (fallback)
        dt_arr = np.diff(t_pos)
        dt_arr[dt_arr == 0] = 1e-6
        vx = np.gradient(x, t_pos)
        vy = np.gradient(y, t_pos)
        vz = np.gradient(z, t_pos)

    # ── Attitude ──
    att_topic = None
    for name in ['vehicle_attitude', 'vehicle_attitude_groundtruth']:
        if name in available:
            att_topic = name
            break
    if att_topic is None:
        print(f"    WARNING: No attitude topic in {ulg_path}")
        return None, None

    att = ulog.get_dataset(att_topic)
    t_att = att.data['timestamp'] / 1e6

    # quaternion fields — try both naming conventions
    try:
        q0 = att.data['q[0]']
        q1 = att.data['q[1]']
        q2 = att.data['q[2]']
        q3 = att.data['q[3]']
    except KeyError:
        try:
            q0 = att.data['q0']
            q1 = att.data['q1']
            q2 = att.data['q2']
            q3 = att.data['q3']
        except KeyError:
            print(f"    WARNING: Cannot parse quaternions in {ulg_path}")
            return None, None

    # quaternion → euler
    roll  = np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2))
    pitch = np.arcsin(np.clip(2*(q0*q2 - q3*q1), -1, 1))
    yaw   = np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2))

    # ── Angular velocity ──
    ang_topic = None
    for name in ['vehicle_angular_velocity', 'sensor_gyro']:
        if name in available:
            ang_topic = name
            break

    if ang_topic and ang_topic == 'vehicle_angular_velocity':
        angvel = ulog.get_dataset(ang_topic)
        t_ang = angvel.data['timestamp'] / 1e6
        p_rate = angvel.data['xyz[0]']
        q_rate = angvel.data['xyz[1]']
        r_rate = angvel.data['xyz[2]']
    elif ang_topic and ang_topic == 'sensor_gyro':
        gyro = ulog.get_dataset(ang_topic)
        t_ang = gyro.data['timestamp'] / 1e6
        p_rate = gyro.data['x']
        q_rate = gyro.data['y']
        r_rate = gyro.data['z']
    else:
        # derive from attitude (fallback)
        print(f"    INFO: No angular velocity topic, deriving from attitude")
        t_ang = t_att
        p_rate = np.gradient(roll, t_att)
        q_rate = np.gradient(pitch, t_att)
        r_rate = np.gradient(yaw, t_att)

    # ── Motor outputs ──
    mot_topic = None
    for name in ['actuator_outputs', 'actuator_motors']:
        if name in available:
            mot_topic = name
            break

    if mot_topic is None:
        print(f"    WARNING: No motor output topic in {ulg_path}")
        return None, None

    motors = ulog.get_dataset(mot_topic)
    t_mot = motors.data['timestamp'] / 1e6

    # find motor output field names
    motor_data = []
    for i in range(4):
        for field in [f'output[{i}]', f'control[{i}]']:
            if field in motors.data:
                motor_data.append(motors.data[field])
                break
        else:
            print(f"    WARNING: Motor {i} field not found in {ulg_path}")
            return None, None

    # PWM → RPM conversion
    pwm_min, pwm_max_val = pwm_range
    rpm = np.column_stack([
        np.clip((m - pwm_min) / (pwm_max_val - pwm_min), 0, 1) * rpm_max
        for m in motor_data
    ])

    # ── Resample to uniform rate ──
    t_start = max(t_pos[0], t_att[0], t_ang[0], t_mot[0]) + 0.5  # skip first 0.5s
    t_end   = min(t_pos[-1], t_att[-1], t_ang[-1], t_mot[-1]) - 0.5
    if t_end <= t_start + 1.0:
        print(f"    WARNING: Log too short after trimming: {ulg_path}")
        return None, None

    t_uniform = np.arange(t_start, t_end, 1.0 / resample_hz)

    states = np.column_stack([
        np.interp(t_uniform, t_pos, x),
        np.interp(t_uniform, t_pos, y),
        np.interp(t_uniform, t_pos, z),
        np.interp(t_uniform, t_att, roll),
        np.interp(t_uniform, t_att, pitch),
        np.interp(t_uniform, t_att, yaw),
        np.interp(t_uniform, t_pos, vx),
        np.interp(t_uniform, t_pos, vy),
        np.interp(t_uniform, t_pos, vz),
        np.interp(t_uniform, t_ang, p_rate),
        np.interp(t_uniform, t_ang, q_rate),
        np.interp(t_uniform, t_ang, r_rate),
    ])

    actions = np.column_stack([
        np.interp(t_uniform, t_mot, rpm[:, i]) for i in range(4)
    ])

    print(f"    Extracted {len(t_uniform)} timesteps ({len(t_uniform)/resample_hz:.1f}s) at {resample_hz} Hz")
    return states, actions


def load_drone_profile(profile_path):
    """Load drone profile YAML for PWM/RPM conversion settings."""
    try:
        import yaml
    except ImportError:
        print("WARNING: pyyaml not installed, using defaults")
        return {}

    with open(profile_path) as f:
        return yaml.safe_load(f)


# ═══════════════════════════════════════════════════════════════════════
# STEP 2: Slice into training windows
# ═══════════════════════════════════════════════════════════════════════

def make_episodes(states, actions, episode_len=240):
    """Split a long continuous log into fixed-length episodes."""
    T = len(states)
    n_episodes = T // episode_len
    if n_episodes == 0:
        print(f"    Log too short ({T} steps) for episode_len={episode_len}, using as single episode")
        # pad to episode_len
        pad_s = np.tile(states[-1:], (episode_len - T, 1))
        pad_a = np.tile(actions[-1:], (episode_len - T, 1))
        return np.expand_dims(np.vstack([states, pad_s]), 0), \
               np.expand_dims(np.vstack([actions, pad_a]), 0)

    ep_s = states[:n_episodes * episode_len].reshape(n_episodes, episode_len, 12)
    ep_a = actions[:n_episodes * episode_len].reshape(n_episodes, episode_len, 4)
    return ep_s, ep_a


def make_windows(states_ep, actions_ep, s_mean, s_std, a_mean, a_std,
                 d_mean, d_std, window=32, stride=8):
    """Build normalized (input, target) windows for Transformer training."""
    xs, ys = [], []
    for ep in range(len(states_ep)):
        s_n = (states_ep[ep] - s_mean) / s_std
        a_n = (actions_ep[ep] - a_mean) / a_std
        d_n = (states_ep[ep, 1:] - states_ep[ep, :-1] - d_mean) / d_std
        x = np.concatenate([s_n[:-1], a_n[:-1]], axis=-1)
        for i in range(0, len(x) - window, stride):
            xs.append(x[i:i+window])
            ys.append(d_n[i:i+window])
    return (torch.tensor(np.array(xs), dtype=torch.float32),
            torch.tensor(np.array(ys), dtype=torch.float32))


# ═══════════════════════════════════════════════════════════════════════
# STEP 3: Model definition (same as src/twin.py)
# ═══════════════════════════════════════════════════════════════════════

class DroneTwin(nn.Module):
    def __init__(self, d_in=16, d_out=12, d_model=128, n_layers=4,
                 n_heads=4, max_len=64):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.tf = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, d_out)

    def forward(self, x):
        T = x.shape[1]
        h = self.embed(x) + self.pos(torch.arange(T, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.tf(h, mask=mask, is_causal=True)
        return self.head(h)


# ═══════════════════════════════════════════════════════════════════════
# STEP 4: Training loop
# ═══════════════════════════════════════════════════════════════════════

def train(Xtr, Ytr, Xva, Yva, checkpoint_path, stats_path,
          device="cuda", epochs=60, batch_size=256, lr=3e-4):
    """Train a DroneTwin from scratch."""
    train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(Xva, Yva), batch_size=batch_size)

    model = DroneTwin().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val = float('inf')

    print(f"\nTraining on {len(Xtr)} windows, validating on {len(Xva)} windows")
    print(f"Model: {sum(p.numel() for p in model.parameters())/1e6:.3f}M parameters")
    print(f"Device: {device}\n")

    for epoch in range(epochs):
        model.train()
        tr_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(x)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        va_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                va_loss += loss_fn(model(x), y).item() * len(x)
        va_loss /= len(val_loader.dataset)

        flag = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), checkpoint_path)
            flag = "  <- saved"
        print(f"  epoch {epoch+1:3d}/{epochs}  train {tr_loss:.4f}  val {va_loss:.4f}{flag}")

    print(f"\nTraining complete. Best val loss: {best_val:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    print(f"Norm stats saved to: {stats_path}")
    return model


# ═══════════════════════════════════════════════════════════════════════
# MAIN — ties it all together
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Train a DroneTwin from PX4 .ulg flight logs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python examples/train_on_ulg.py --logs flight1.ulg flight2.ulg --output checkpoints/my_twin.pt
  python examples/train_on_ulg.py --logs data/*.ulg --output checkpoints/my_twin.pt --epochs 100
  python examples/train_on_ulg.py --logs sample.ulg --output test_twin.pt --device cpu
        """
    )
    parser.add_argument('--logs', nargs='+', required=True,
                        help='One or more .ulg flight log files')
    parser.add_argument('--output', default='checkpoints/drone_twin.pt',
                        help='Output checkpoint path (default: checkpoints/drone_twin.pt)')
    parser.add_argument('--stats', default=None,
                        help='Output norm stats path (default: same dir as --output)')
    parser.add_argument('--profile', default=None,
                        help='Drone profile YAML (for PWM→RPM conversion)')
    parser.add_argument('--hz', type=int, default=48,
                        help='Resample rate in Hz (default: 48)')
    parser.add_argument('--epochs', type=int, default=60,
                        help='Training epochs (default: 60)')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size (default: 256)')
    parser.add_argument('--device', default='cuda',
                        help='Device: cuda or cpu (default: cuda)')
    parser.add_argument('--val-split', type=float, default=0.1,
                        help='Validation split fraction (default: 0.1)')
    parser.add_argument('--window', type=int, default=32,
                        help='Context window length (default: 32)')
    parser.add_argument('--episode-len', type=int, default=240,
                        help='Episode length in timesteps (default: 240)')
    args = parser.parse_args()

    # default stats path
    if args.stats is None:
        out_dir = os.path.dirname(args.output) or '.'
        args.stats = os.path.join(out_dir, 'norm_stats.npz')

    # load drone profile if provided
    profile = {}
    if args.profile:
        profile = load_drone_profile(args.profile)
        print(f"Loaded drone profile: {args.profile}")

    rpm_max = profile.get('drone', {}).get('max_rpm', 21702)
    pwm_range = tuple(profile.get('action_mapping', {}).get('pwm_range', [1000, 2000]))

    # ── Parse all .ulg files ──
    print(f"\n{'='*60}")
    print(f"STEP 1: Parsing {len(args.logs)} flight log(s)")
    print(f"{'='*60}")

    all_states, all_actions = [], []
    for log_path in args.logs:
        if not os.path.exists(log_path):
            print(f"  SKIP: {log_path} not found")
            continue
        states, actions = parse_ulg(log_path, args.hz, rpm_max, pwm_range)
        if states is not None:
            ep_s, ep_a = make_episodes(states, actions, args.episode_len)
            all_states.append(ep_s)
            all_actions.append(ep_a)
            print(f"    → {ep_s.shape[0]} episodes of {ep_s.shape[1]} steps")

    if not all_states:
        print("\nERROR: No valid data extracted from any log file.")
        print("Check that your .ulg files contain these topics:")
        print("  - vehicle_local_position (x, y, z, vx, vy, vz)")
        print("  - vehicle_attitude (q[0..3])")
        print("  - vehicle_angular_velocity (xyz[0..2])")
        print("  - actuator_outputs (output[0..3])")
        sys.exit(1)

    all_states = np.concatenate(all_states, axis=0)
    all_actions = np.concatenate(all_actions, axis=0)
    print(f"\nTotal: {all_states.shape[0]} episodes × {all_states.shape[1]} steps")

    # ── Train/val split ──
    n = len(all_states)
    n_val = max(1, int(n * args.val_split))
    n_train = n - n_val
    tr_s, tr_a = all_states[:n_train], all_actions[:n_train]
    va_s, va_a = all_states[n_train:], all_actions[n_train:]
    print(f"Split: {n_train} train / {n_val} val episodes")

    # ── Compute normalization stats ──
    print(f"\n{'='*60}")
    print(f"STEP 2: Computing normalization statistics")
    print(f"{'='*60}")

    deltas = tr_s[:, 1:] - tr_s[:, :-1]
    s_mean = tr_s.reshape(-1, 12).mean(0)
    s_std  = tr_s.reshape(-1, 12).std(0) + 1e-6
    a_mean = tr_a.reshape(-1, 4).mean(0)
    a_std  = tr_a.reshape(-1, 4).std(0) + 1e-6
    d_mean = deltas.reshape(-1, 12).mean(0)
    d_std  = deltas.reshape(-1, 12).std(0) + 1e-6

    os.makedirs(os.path.dirname(args.stats) or '.', exist_ok=True)
    np.savez(args.stats, s_mean=s_mean, s_std=s_std,
             a_mean=a_mean, a_std=a_std, d_mean=d_mean, d_std=d_std)
    print(f"  Saved: {args.stats}")
    print(f"  State mean (pos): [{s_mean[0]:.3f}, {s_mean[1]:.3f}, {s_mean[2]:.3f}]")
    print(f"  Action std:       [{a_std[0]:.0f}, {a_std[1]:.0f}, {a_std[2]:.0f}, {a_std[3]:.0f}] RPM")

    # ── Build training windows ──
    print(f"\n{'='*60}")
    print(f"STEP 3: Building training windows (window={args.window})")
    print(f"{'='*60}")

    Xtr, Ytr = make_windows(tr_s, tr_a, s_mean, s_std, a_mean, a_std,
                            d_mean, d_std, args.window)
    Xva, Yva = make_windows(va_s, va_a, s_mean, s_std, a_mean, a_std,
                            d_mean, d_std, args.window)
    print(f"  Train: {Xtr.shape}")
    print(f"  Val:   {Xva.shape}")

    # ── Train ──
    print(f"\n{'='*60}")
    print(f"STEP 4: Training DroneTwin ({args.epochs} epochs)")
    print(f"{'='*60}")

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("  WARNING: CUDA not available, falling back to CPU")
        device = 'cpu'

    model = train(Xtr, Ytr, Xva, Yva, args.output, args.stats,
                  device=device, epochs=args.epochs, batch_size=args.batch_size)

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"DONE — your twin is ready")
    print(f"{'='*60}")
    print(f"  Checkpoint:  {args.output}")
    print(f"  Norm stats:  {args.stats}")
    print(f"  Episodes:    {n_train} train + {n_val} val")
    print(f"  Parameters:  {sum(p.numel() for p in model.parameters())/1e6:.3f}M")
    print(f"\nNext steps:")
    print(f"  1. Run fault detection:")
    print(f"     python src/fault_detection.py --checkpoint {args.output} --stats {args.stats}")
    print(f"  2. Start live dashboard:")
    print(f"     python examples/live_monitor.py --checkpoint {args.output}")


if __name__ == '__main__':
    main()
