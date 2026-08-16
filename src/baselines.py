"""Architecture comparison: Transformer vs MLP vs LSTM for fault detection.

Trains all three on the same data, runs the same fault scenarios, and reports
detection latency + prediction accuracy. Key finding: prediction accuracy and
detection sensitivity are decoupled.
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from twin import DroneTwin, MLPTwin, LSTMTwin, load_twin
from dataset import (collect_pid_data, compute_norm_stats,
                     make_windows, load_norm_stats)
from fault_detection import (monitored_flight, detect_threshold, detect_cusum)
from utils import rollout_error


def train_baseline(model, Xtr, Ytr, Xva, Yva, device, epochs=40):
    tl = DataLoader(TensorDataset(Xtr, Ytr), batch_size=256, shuffle=True)
    vl = DataLoader(TensorDataset(Xva, Yva), batch_size=256)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best, best_state = float('inf'), None
    for epoch in range(epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); va = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                va += loss_fn(model(x), y).item() * len(x)
        va /= len(vl.dataset)
        if va < best:
            best = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/twin_best.pt',
                    help='Pre-trained Transformer checkpoint')
    ap.add_argument('--stats', default='checkpoints/norm_stats.npz')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else 'cpu'

    # data for training baselines
    states, actions = collect_pid_data(args.episodes)
    n_tr = int(0.9 * len(states))
    tr_s, tr_a = states[:n_tr], actions[:n_tr]
    va_s, va_a = states[n_tr:], actions[n_tr:]
    stats = load_norm_stats(args.stats)

    Xtr, Ytr = make_windows(tr_s, tr_a, stats)
    Xva, Yva = make_windows(va_s, va_a, stats)

    # Transformer = pre-trained; MLP + LSTM trained fresh
    transformer = load_twin(args.checkpoint, DroneTwin, device)
    mlp, _ = train_baseline(MLPTwin().to(device), Xtr, Ytr, Xva, Yva, device)
    lstm, _ = train_baseline(LSTMTwin().to(device), Xtr, Ytr, Xva, Yva, device)

    archs = [('Transformer', transformer), ('MLP', mlp), ('LSTM', lstm)]
    faults = ['none', 'mass', 'wind', 'motor']

    print(f"\n{'Arch':<12} {'Fault':<8} {'Instant':<10} {'CUSUM':<10} {'Roll@20'}")
    print('-' * 50)
    for name, mdl in archs:
        nom = np.linalg.norm(
            monitored_flight(mdl, stats, 'none', device=device)[1], axis=1)
        baseline = nom[48:].mean(); thr = 3.0 * baseline
        roll = rollout_error(mdl, va_s, va_a, stats, device=device)[20]
        for ft in faults[1:]:
            _, res, fs = monitored_flight(mdl, stats, ft, device=device)
            rm = np.linalg.norm(res, axis=1)
            di = detect_threshold(rm, fs, thr)
            dc = detect_cusum(rm, fs, baseline)
            li = f"{(di-fs)/48*1000:.0f}ms" if di != -1 else "N/D"
            lc = f"{(dc-fs)/48*1000:.0f}ms" if dc != -1 else "N/D"
            print(f"{name:<12} {ft:<8} {li:<10} {lc:<10} {roll:.3f}m")


if __name__ == '__main__':
    main()
