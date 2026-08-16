# drone-twin

**Transformer-Based Digital Twin for Quadrotor Dynamics Prediction, Control & Fault Detection**

A GPT-style causal Transformer learns quadrotor flight dynamics from data and serves as a *digital twin* - used here for model-predictive control and, more successfully, for real-time fault detection.

---

## TL;DR

- A Transformer twin predicts drone dynamics to **3.5 cm** over a 20-step horizon.
- Used inside MPPI for tracking, it works for ~6 s then hits *model exploitation* - a known limitation, honestly documented.
- Repurposed as a **fault monitor**, it detects wind gusts and motor faults in **21 ms** and gradual mass changes in **250 ms**.
- A three-architecture study (Transformer / LSTM / MLP) reveals a key finding: **prediction accuracy and detection sensitivity are decoupled** - the best predictor is not the best detector.

---

## Key Results

| Metric | Transformer | MLP | LSTM |
|---|---|---|---|
| Prediction error @ 20 steps | **0.060 m** | 0.069 m | 0.103 m |
| Prediction error @ 50 steps | **0.620 m** | 1.031 m | 0.788 m |
| Wind-gust detection latency | 21 ms | 21 ms | 21 ms |
| Motor-fault detection latency | 21 ms | 21 ms | 21 ms |
| Mass-change detection latency | 562 ms | 104 ms | **21 ms** |
| Baseline residual noise | 0.255 | 0.040 | **0.010** |

**Key finding:** prediction accuracy (Transformer wins) and detection sensitivity (LSTM/MLP win) are *decoupled* properties. The Transformer's higher per-step prediction variance raises its detection threshold, slowing detection of subtle faults - even though it is the most accurate long-horizon predictor.

---

## Project Modules

### Module 1 - Learned Dynamics
A causal Transformer predicts next-state deltas from a 32-step (state, action) history. Trained on 600 episodes of PID-guided simulated flight. The single most important design choice was reducing action noise from σ=800 to σ=200 RPM - this raised the signal-to-noise ratio enough for the model to learn that motor commands drive altitude changes.

**Figure 1 - open-loop rollout:** twin's imagination (red) tracks reality (green) to 3.5 cm over the 15-step MPPI horizon.

### Module 2 - Model-Predictive Control
The twin is used as the dynamics model inside an MPPI controller (1500 parallel GPU rollouts, 15-step horizon). Achieves 0.75 m mean tracking error over a 6-second window before diverging due to **model exploitation** - the controller optimizing against regions where the learned model is unreliable (Chua et al., 2018). This limitation motivated the pivot to fault detection.

**Figure 2 - closed-loop tracking:** circle-following with mean error 0.75 m.

### Module 3 - Fault Detection (core contribution)
PID flies the drone; the Transformer monitors prediction residuals. When dynamics change, the residual spikes.

- Wind gust & motor degradation: detected in **21 ms** (single control step).
- Gradual +30% mass: detected in **250 ms** via a CUSUM detector.
- Distinct per-dimension residual signatures enable fault *classification*, not just detection.

**Figures 4a-4d, 5a-5d:** residual traces, per-dimension heatmaps, CUSUM sensitivity, and the architecture comparison.

---

## Repository Structure

```
drone-twin/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── src/
│   ├── twin.py              # DroneTwin, MLPTwin, LSTMTwin architectures
│   ├── dataset.py           # data collection, normalization, windowing
│   ├── train.py             # training loop
│   ├── mppi.py              # MPPI controller + twin_rollout
│   ├── fault_detection.py   # PID + twin monitoring, residual computation
│   ├── baselines.py         # architecture comparison experiment
│   └── utils.py             # shared helpers
│
├── notebooks/
│   └── drone_twin_final.ipynb   # complete end-to-end Colab notebook
│
├── configs/
│   ├── twin_config.yaml     # architecture hyperparameters
│   ├── mppi_config.yaml     # MPPI settings (locked)
│   └── data_config.yaml     # dataset collection parameters
│
├── examples/
│   └── train_on_ulg.py      # train the twin from real PX4 flight logs
│
├── figures/                 # all thesis figures (PNG, 200 dpi)
├── checkpoints/             # twin_best.pt + norm_stats.npz (see note)
│
└── docs/
    ├── architecture.md
    ├── data_design.md
    ├── model_exploitation.md
    └── fault_detection.md
```

> **Note:** `checkpoints/twin_best.pt` and `norm_stats.npz` are the trained model and its normalization statistics. They are stored via Git LFS or linked externally due to size.

---

## Quick Start

### Colab (recommended)
Open `notebooks/drone_twin_final.ipynb`, set runtime to T4 GPU, and Run All.

### Local
```bash
git clone https://github.com/YOUR_USERNAME/drone-twin.git
cd drone-twin
pip install -r requirements.txt
```

Train from scratch (simulated data):
```bash
python src/train.py --episodes 600 --output checkpoints/twin_best.pt
```

Run fault detection:
```bash
python src/fault_detection.py --checkpoint checkpoints/twin_best.pt
```

Compare architectures:
```bash
python src/baselines.py --checkpoint checkpoints/twin_best.pt
```

Train on your own PX4 flight log:
```bash
python examples/train_on_ulg.py --logs my_flight.ulg --output checkpoints/my_twin.pt
```

---

## State & Action Representation

**State (12-dim):**
| Index | Variable | Description |
|---|---|---|
| 0-2 | x, y, z | Position [m] |
| 3-5 | φ, θ, ψ | Attitude (roll, pitch, yaw) [rad] |
| 6-8 | vx, vy, vz | Linear velocity [m/s] |
| 9-11 | p, q, r | Angular velocity [rad/s] |

**Action (4-dim):** motor RPMs for rotors 0-3.

---

## Tech Stack

Python · PyTorch · gym-pybullet-drones · MPPI  · Google Colab (T4 GPU)

---

## References

1. Janner et al., *Offline RL as One Big Sequence Modeling Problem* (Trajectory Transformer), NeurIPS 2021.
2. Chen et al., *Decision Transformer*, NeurIPS 2021.
3. Chua et al., *Deep RL in a Handful of Trials using Probabilistic Dynamics Models* (PETS), NeurIPS 2018.
4. Bauersfeld et al., *NeuroBEM: Hybrid Aerodynamic Quadrotor Model*, RSS 2021.
5. Giral et al., *Transformer-Based Fault-Tolerant Control for Fixed-Wing UAVs*, 2024.
6. Salzmann et al., *Real-time Neural MPC*, IEEE RA-L 2023.




