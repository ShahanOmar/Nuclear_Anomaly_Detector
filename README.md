# Anomaly detection on simulated reactor coolant-loop sensor data

A small experiment comparing a rule-based alarm with two learned detectors on
synthetic sensor data from a simplified pressurised water reactor (PWR)
primary loop.

**This is a learning project. The data is simulated with simple linear
relationships, and nothing here says anything about the safety of real
reactors.**

## Question

At the same false-alarm budget, does a detector that learns how sensors relate
to each other catch faults that fixed limits on each sensor miss?

## Short answer

One learned detector did, and the other failed completely.

- **Rule-based limits** caught both large faults but missed every sensor drift
  (0 of 10).
- **Mahalanobis distance** caught all 30 injected faults, and was faster on
  both faults that the rules also caught.
- **Isolation Forest** caught none of the 30 faults.

## Simulated plant

Five channels are sampled every 10 s: reactor power, hot-leg and cold-leg
temperature, pressuriser pressure, and an area radiation monitor. They are
linked through the heat balance (ΔT ∝ power / flow), a simplified temperature
control program, and pressure control. Process variables follow a
mean-reverting random process, and each sensor adds measurement noise.

Each run lasts 1000 minutes and includes a planned power reduction of 5–15%.
This is normal operation, so it tests for false alarms.

## Injected faults (test runs only)

| Fault | What happens | Sensors affected |
|---|---|---|
| Coolant flow loss | Flow falls ~12% over 20 min | T_hot up, T_cold down, pressure slightly up |
| T_hot sensor drift | Reading drifts ~3 °C high over 100 min | T_hot only |
| Small coolant leak | Gradual over 30 min | Pressure down, radiation up |

Fault sizes vary ±20% between runs.

## Method

- Training: 3 normal runs. Validation: 2 normal runs. Test: 10 runs, each with
  all three faults.
- Features: 5-minute trailing mean of each channel.
- Detectors: per-channel z-score limits (rule-based), Isolation Forest,
  Mahalanobis distance.
- Each threshold is set on validation data so that the final alarm is on for at
  most 0.2% of normal samples. Every detector gets the same false-alarm budget.
- An alarm needs 3 consecutive samples (30 s) above the threshold.

## Results

Faults detected, with median delay from the start of the fault:

| Fault | Rule-based | Isolation Forest | Mahalanobis |
|---|---|---|---|
| Coolant flow loss | 10/10, 5.3 min | 0/10 | 10/10, 4.4 min |
| Small coolant leak | 10/10, 12.3 min | 0/10 | 10/10, 5.8 min |
| T_hot sensor drift | 0/10 | 0/10 | 10/10, 11.0 min |

Sample-by-sample metrics, averaged over the 10 test runs:

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Rule-based | 0.99 | 0.55 | 0.71 |
| Isolation Forest | 0.00 | 0.00 | 0.00 |
| Mahalanobis | 0.99 | 0.92 | 0.95 |

![Telemetry and alarms](results/telemetry_and_alarms.png)

![Anomaly scores](results/anomaly_scores.png)

![Detection delay](results/detection_delay.png)

### Why they behaved differently

**The rules missed the drift because it looks normal on its own.** The planned
power reduction moves T_hot by more than the drift does, so the limits have to
be wide enough to allow it. The drift stays inside them.

**Mahalanobis distance caught it because it compares sensors.** T_hot rising
while power stays the same breaks the usual relationship between them, even
though neither reading is extreme.

**Isolation Forest scored the power reduction as more unusual than the real
faults.** Its threshold had to sit above that normal event, and no fault ever
reached it. It gave no sign that it was failing.

## False alarms

In these 10 test runs, every false alarm happened during the planned power
reduction. That event is rare in the training data (one per run, three runs),
so all three detectors are least certain there.

## Limitations

- The simulator is linear with well-behaved noise, which suits Mahalanobis
  distance. Real plant data would be harder.
- I chose the fault types and sizes, so they may be easier or harder to detect
  than real ones.
- There are only 3 training runs, 2 validation runs and 10 test runs.
- Isolation Forest was not tuned beyond its number of trees, so this result
  says little about the method in general.

## How to run

    pip install -r requirements.txt
    python run_experiment.py

Random seeds are fixed, so results should match closely. Small differences are
possible between library versions, which are recorded in
`results/run_info.json`.

## Acknowledgements

I used an AI assistant to review my original code, help redesign the
experiment and draft this README. I ran the experiments and checked the
results myself.
