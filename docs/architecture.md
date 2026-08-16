# Architecture

## DroneTwin (primary model)
GPT-style decoder-only causal Transformer. ~805K parameters.

- Input: 32-step window of `[state_12, action_4]` = 16-dim tokens
- Output: normalized state delta (predict change, not absolute next state)
- 4 layers, 4 heads, d_model=128, norm_first=True
- Causal masking: each step attends only to the past

## Design choices
- **Predict deltas, not absolute states** -- smaller dynamic range, easier to learn.
- **32-step context** -- ~670 ms at 48 Hz; enough to infer dynamics changes.
- **128-dim, 4 layers** -- smallest architecture achieving <0.05 m rollout error
  at 20 steps. Larger models did not improve meaningfully on this dataset.

## Baselines
- **MLPTwin** -- 3-layer feedforward, processes each timestep independently.
  No temporal memory. Tests whether sequence modeling matters.
- **LSTMTwin** -- 2-layer LSTM. Has memory but no attention. Tests whether
  attention specifically (vs generic recurrence) matters.
