# Dataset Design

## The SNR fix (most important lesson)
Original data used action noise sigma=800 RPM. The real control signal
("thrust 5% above hover to climb") was smaller than the noise, so the
Transformer learned to ignore actions entirely -- it could not predict that
more thrust means more climb.

Reducing to sigma=200 RPM made the signal dominate the noise. The twin then
correctly learned action -> dynamics relationships.

**Diagnostic that revealed this:** feeding a hover state with 5% more thrust
produced *less* predicted climb than hover input. Actions were decoupled from
vertical dynamics in the broken model.

## Two-target episodes
Each episode commands PID to fly to target1, then switch to target2 at a
random time. This ensures the data contains acceleration, deceleration, and
thrust transients across diverse position/altitude combinations.
