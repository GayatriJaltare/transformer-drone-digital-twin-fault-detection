"""Training loop for the drone twin."""
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from twin import DroneTwin, MLPTwin, LSTMTwin
from dataset import (collect_pid_data, compute_norm_stats, make_windows)


def train_model(model, Xtr, Ytr, Xva, Yva, checkpoint_path,
                device="cuda", epochs=60, batch_size=256, lr=3e-4):
    """Train a twin model, saving the best-val checkpoint."""
    tl = DataLoader(TensorDataset(Xtr, Ytr), batch_size=batch_size, shuffle=True)
    vl = DataLoader(TensorDataset(Xva, Yva), batch_size=batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val = float('inf')

    for epoch in range(epochs):
        model.train(); tr_loss = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * len(x)
        tr_loss /= len(tl.dataset)

        model.eval(); va_loss = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                va_loss += loss_fn(model(x), y).item() * len(x)
        va_loss /= len(vl.dataset)

        flag = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), checkpoint_path)
            flag = "  <- saved"
        print(f"epoch {epoch+1:3d}/{epochs}  train {tr_loss:.4f}  val {va_loss:.4f}{flag}")

    print(f"Best val loss: {best_val:.4f}")
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description="Train the drone twin")
    ap.add_argument('--episodes', type=int, default=600)
    ap.add_argument('--noise-std', type=float, default=200)
    ap.add_argument('--output', default='checkpoints/twin_best.pt')
    ap.add_argument('--stats', default='checkpoints/norm_stats.npz')
    ap.add_argument('--arch', default='transformer',
                    choices=['transformer', 'mlp', 'lstm'])
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    print("Collecting data...")
    states, actions = collect_pid_data(args.episodes, noise_std=args.noise_std)

    n_tr = int(0.9 * len(states))
    tr_s, tr_a = states[:n_tr], actions[:n_tr]
    va_s, va_a = states[n_tr:], actions[n_tr:]

    stats = compute_norm_stats(tr_s, tr_a, save_path=args.stats)
    Xtr, Ytr = make_windows(tr_s, tr_a, stats)
    Xva, Yva = make_windows(va_s, va_a, stats)

    model_class = {'transformer': DroneTwin, 'mlp': MLPTwin,
                   'lstm': LSTMTwin}[args.arch]
    model = model_class().to(device)
    print(f"Training {args.arch} "
          f"({sum(p.numel() for p in model.parameters())/1e6:.3f}M params)")

    train_model(model, Xtr, Ytr, Xva, Yva, args.output,
                device=device, epochs=args.epochs)
    print(f"Saved checkpoint: {args.output}")
    print(f"Saved norm stats: {args.stats}")


if __name__ == '__main__':
    main()
