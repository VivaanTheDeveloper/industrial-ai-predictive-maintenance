# Industrial AI: Predictive Maintenance

Bearing fault diagnosis from vibration signals, built on the CWRU bearing dataset. It extends a
MATLAB course project I did in a team of four, *Vibration Signal Analysis for Fault Detection in
Rotating Machinery*.

**Status:** data is verified ([details](data/README.md)) and features are built
([details](docs/features.md)). Models are
tuned and tested. The API and dashboard are next; see [PROGRESS.md](PROGRESS.md).

**Scope:** Phase 1 diagnoses the bearing's *current* condition (normal, inner race, ball or outer
race fault). It does not predict remaining useful life, and it does not detect imbalance or
misalignment.

## Results

Trained on motor loads 0, 1 and 2 HP, tested once on 3 HP ([all metrics](results/comparison.md),
[discussion](docs/final_results.md)). Scores are macro-F1.

| Model | New load | New load and new fault size |
|---|---|---|
| Logistic regression (chosen) | 0.982 | 0.750 |
| Random forest | 0.980 | 0.701 |
| XGBoost | 0.972 | 0.693 |
| 1D CNN | 0.999 | 0.504 |

The chosen model raised no false alarms and missed no faults on the new load, but that test has only
14 recordings, one of them Normal. Naming a fault of a size it has not seen is still unreliable. The
model was [chosen](docs/model_choice.md) before the 3 HP test.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and GNU Make.

```
make setup
make data
make features
make test
```
