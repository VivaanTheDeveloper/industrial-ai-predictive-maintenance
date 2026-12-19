# Industrial AI: Predictive Maintenance

Bearing fault diagnosis from vibration signals, built on the CWRU bearing dataset. It extends a
MATLAB course project I did in a team of four, *Vibration Signal Analysis for Fault Detection in
Rotating Machinery*.

**Status:** data is verified ([details](data/README.md)) and features are built
([details](docs/features.md)). Models are
tuned and tested, and the API and dashboard work. the API and dashboard also run in Docker; see [PROGRESS.md](PROGRESS.md).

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

## API

`make serve` starts the API at http://127.0.0.1:8000, with interactive documentation at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status and model version |
| `GET /model/info` | Classes, features, training summary and test scores |
| `POST /predict` | Diagnose a signal sent as JSON: `signal` (g), `fs` (Hz), `rpm` |
| `POST /predict/file` | The same for a `.mat` or one-column `.csv` file |

The answer holds class probabilities for every 0.34 s window, the [alert state](docs/alerts.md), and
whether the envelope spectrum supports the diagnosis. It needs drive-end acceleration sampled at
12 kHz or faster, and at least one window.

One window takes 7.0 ms to process (median; 95th percentile 8.0 ms), or 15.0 ms (16.2 ms) as a
request to the API on the same laptop ([details](results/latency.json)).

## Dashboard

Start the API with `make serve`, then in a second terminal:

```
make demo-data
make dashboard
```

It opens at http://localhost:8501 and gets every diagnosis from the API (`API_URL` sets another
address).

| Page | Shows |
|---|---|
| Machine status | State, likely fault, confidence, evidence and suggested action |
| Signal explorer | Envelope spectrum with the defect frequencies marked, waveform and spectrum |
| Live monitoring | A recording replayed window by window, with the state changing as it goes |
| Model report | Test scores and confusion matrices, read from `results/` |
| About | Scope and limits |

`make demo-data` cuts short samples from the downloaded 3 HP recordings. They are CWRU data, so they
are not part of this repository.

<!-- TODO: screenshots or a short GIF of the dashboard -->

## Docker

```
docker compose up --build
```

Then open http://localhost:8501. The trained model is in this repository, so you can upload a file
straight away. For the sample signals, run `make data` and `make demo-data` first; Docker reads them
from `data/demo`. They are never copied into an image.

`make docker-test` checks that both services answer.

| Image | Download size | Size on disk |
|---|---|---|
| API | 179 MB | 794 MB |
| Dashboard | 266 MB | 1.2 GB |

Sizes are from `docker images` on Docker 29.10.2. Most of the space is SciPy, pandas and, for the
dashboard, PyArrow. PyTorch and XGBoost are left out because serving does not use them.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and GNU Make.

```
make setup
make data
make features
make test
```
