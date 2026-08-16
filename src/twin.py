"""Neural dynamics models for the drone digital twin.

Three architectures sharing the same input/output interface:
    Input:  (batch, seq_len, 16)  -- [state_12, action_4] per timestep
    Output: (batch, seq_len, 12)  -- predicted normalized state delta

DroneTwin (Transformer) is the primary model. MLPTwin and LSTMTwin are
baselines for the architecture comparison.
"""
import torch
import torch.nn as nn


class DroneTwin(nn.Module):
    """GPT-style causal Transformer. Predicts next-state deltas from history.

    ~805K parameters. Causal masking so each step attends only to the past.
    """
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


class MLPTwin(nn.Module):
    """Feedforward baseline. Processes each timestep independently -- NO memory."""
    def __init__(self, d_in=16, d_out=12, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


class LSTMTwin(nn.Module):
    """LSTM baseline. Memory via hidden state, but no attention."""
    def __init__(self, d_in=16, d_out=12, hidden=128, n_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, n_layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, d_out)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h)


def load_twin(checkpoint_path, model_class=DroneTwin, device="cuda"):
    """Load a trained twin from a checkpoint file."""
    model = model_class().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"Loaded {n/1e6:.3f}M params from {checkpoint_path}")
    return model
