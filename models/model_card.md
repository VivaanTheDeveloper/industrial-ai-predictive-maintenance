# Model card: bearing fault classifier

The served model, `logistic_regression@45080e1`. Its full record, including settings, features and
training recordings, is in [metadata.json](logistic_regression/metadata.json).

| | |
|---|---|
| Type | Logistic regression on scaled features, with class weights |
| Input | 32 features from a 0.34 s window (4096 samples at 12 kHz) of drive-end acceleration, plus shaft speed |
| Output | Probabilities for `normal`, `inner_race`, `ball` and `outer_race` |
| Size | About 3 KB |
| Trained on | 42 CWRU recordings at 0, 1 and 2 HP (2406 half-overlapping windows, 1746 to 1797 RPM) |
| Tested on | 14 recordings at 3 HP, once |

## Intended use

- Learning and demonstration: how vibration signals can show which part of a bearing is damaged.
- A starting point for a monitoring system that is retrained and tested on its own machines.

**Not for:**

- Deciding alone whether a real machine is safe to run.
- Other bearings, machines or sensor positions without new data and testing. The defect frequencies are
  set for the SKF 6205-2RS JEM.
- Predicting when a bearing will fail.
- Finding imbalance, misalignment or looseness. The model knows four classes, so it will force any
  other problem into one of them.

## Performance at 3 HP

| Measure | New load | New load and new fault size |
|---|---|---|
| Macro-F1 | 0.982 | 0.750 |
| False alarms (healthy windows called faulty) | 0.000 | 0.000 |
| Missed faults (faulty windows called healthy) | 0.000 | 0.003 |
| Recall: ball | 1.000 | 0.966 |
| Recall: inner race | 0.943 | 0.716 |
| Recall: outer race | 0.990 | 0.675 |
| Recall: healthy | 1.000 | 1.000 |
| Recordings named correctly by majority vote | 14 of 14 | 13 of 16 |

Sources: [new load](../results/final/new_load.md), [new fault size](../results/final/new_size.md). In
the new-size test the one healthy recording counts three times, once per held-out size.

With each load held out in turn, macro-F1 is 0.988 ± 0.005
([table](../results/final/lolo.md)). Three of those four folds use settings tuned on the same loads, so
this is slightly optimistic.

Features and model take 8.0 ms per window at the 95th percentile on an Intel i5-11400H
([details](../results/latency.json)).

## Known failure modes

- **Unseen fault sizes.** The model usually notices the fault but may name the wrong part. The most
  common mistake is calling an outer-race fault a ball fault.
- **0.014" faults.** All seven wrong windows in the new-load test come from two 0.014" recordings. In
  cross-validation, no 0.014" outer-race window was named correctly when that size was missing from
  training.
- **Ball faults have little physical evidence.** They rarely show a clear envelope peak, so the alert
  says the type is less certain.
- **High confidence when wrong.** The probabilities were not checked for calibration.
- **Speeds outside 1746 to 1797 RPM** were not in the training data. The 3 HP test, at slightly lower
  speeds, is the furthest it has been tested.

## Built-in safeguards

The service refuses signals that are too short, contain invalid values, or have a flat stretch that
suggests a dead sensor. Alarms need 3 of the last 5 windows, and each one says whether the envelope
spectrum agrees.

## Data limits

CWRU faults were machined into the bearings, on one test rig, with one recording per fault and load. The
same damaged bearings appear at every load, so the training and test sets share bearings but not
recordings. Only four healthy recordings exist, one per load. See [data/README.md](../data/README.md).

## How it was chosen

By a rule fixed before tuning: among models within 0.01 of the best new-load score, take the best
new-fault-size score, using 0, 1 and 2 HP only. The choice was close, and a more cautious estimate
favoured XGBoost. The CNN later scored higher at 3 HP on a new load, but switching would have meant
choosing on the test set. See [model_choice.md](../docs/model_choice.md).
