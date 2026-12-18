# Industrial AI: Predictive Maintenance

Bearing fault diagnosis from vibration signals, built on the CWRU bearing dataset. It extends a
MATLAB course project I did in a team of four, *Vibration Signal Analysis for Fault Detection in
Rotating Machinery*.

**Status:** data is verified ([details](data/README.md)) and features are built
([details](docs/features.md)). First models are
cross-validated ([tables](results/cv)); there are no final test results yet; see [PROGRESS.md](PROGRESS.md).

**Scope:** Phase 1 diagnoses the bearing's *current* condition (normal, inner race, ball or outer
race fault). It does not predict remaining useful life, and it does not detect imbalance or
misalignment.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and GNU Make.

```
make setup
make data
make features
make test
```
