# Fault Detection via Prediction Residuals

## Method
PID flies the drone. The twin predicts each next state; the residual
|predicted - actual| is monitored. Under nominal flight the residual is small
(the twin is accurate). When dynamics change, prediction and reality diverge
and the residual spikes.

## Detectors
- **Threshold** -- fault if residual magnitude > 3x nominal baseline. Catches
  abrupt faults in one control step.
- **CUSUM** -- accumulates small deviations over time. Catches gradual
  parametric drift that never spikes above the instantaneous threshold.

## Results
| Fault | Method | Latency |
|---|---|---|
| Wind gust | threshold | 21 ms |
| Motor -30% | threshold | 21 ms |
| Mass +30% | CUSUM (sensitive) | 250 ms |

## Fault signatures
Per-dimension residuals differ by fault type:
- Mass change -> vertical-velocity channels
- Wind gust -> angular-velocity channels (p, q)
- Motor degradation -> roll + angular-velocity channels

This enables fault *classification*, not just detection.

## Key finding: accuracy != sensitivity
The Transformer is the best predictor but has the highest baseline residual
noise, which raises its detection threshold and slows detection of subtle
faults. The LSTM, a weaker predictor, has lower noise and detects the mass
change fastest. Prediction accuracy and detection sensitivity are decoupled
properties -- motivating hybrid designs (Transformer for prediction, simpler
model for monitoring).
