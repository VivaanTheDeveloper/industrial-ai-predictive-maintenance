# Industrial AI: Predictive Maintenance

[![CI](https://github.com/VivaanTheDeveloper/industrial-ai-predictive-maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/VivaanTheDeveloper/industrial-ai-predictive-maintenance/actions/workflows/ci.yml)

This project diagnoses bearing faults from vibration. It takes a signal from an accelerometer on a
motor, says whether the bearing is healthy or has an inner-race, ball or outer-race fault, and
raises a maintenance alert with the physical evidence behind it. It covers the whole path: verified
public data, signal processing, models tested on operating conditions they have not seen, a FastAPI
service, a Streamlit dashboard, Docker and tests.

**Scope:** this is fault diagnosis, the first phase of a predictive maintenance system. It describes
the bearing's condition now. It does not predict when a bearing will fail, and it does not detect
imbalance or misalignment.

<!-- TODO: screenshots or a short GIF of the dashboard -->

## Results

Models were trained on motor loads of 0, 1 and 2 HP and tested once on 3 HP. Scores are macro-F1,
which gives each of the four classes equal weight.

| Model | New load (3 HP) | New load and new fault size | Leave one load out |
|---|---|---|---|
| **Logistic regression (served)** | 0.982 | 0.750 | 0.988 ± 0.005 |
| Random forest | 0.980 | 0.701 | 0.994 ± 0.008 |
| XGBoost | 0.972 | 0.693 | 0.992 ± 0.012 |
| 1D CNN on raw signal | 0.999 | 0.504 | 1.000 ± 0.001 |
| Always the most frequent class | 0.167 | 0.144 | 0.168 ± 0.002 |

[All metrics](results/comparison.md) · [Discussion](docs/final_results.md) ·
[Model card](models/model_card.md)

<img src="results/final/confusion_logistic_regression.png" width="440"
     alt="Confusion matrix of the served model at 3 HP: 7 of 407 windows are wrong, all called ball faults">

*The served model at 3 HP. Each count is one 0.34 s window.*

### What I learned

- **A new load is nearly solved; a new fault size is not.** The fault is still detected, but its type
  is often wrong.
- **The best score on the main test came from the model that generalised worst.** The CNN leads on a
  new load and is last of the trained models on a new fault size. Logistic regression was
  [chosen before the test](docs/model_choice.md) for its new-size score, and I did not switch
  afterwards.
- **Detecting a fault is easy here; naming it is the hard part.** My old rule, limits on RMS and
  kurtosis reset on the training data, already separates faulty from healthy perfectly at 3 HP.
- **Envelope features help with new faults, not new loads.** In cross-validation with a random forest,
  removing them changes the new-load score from 0.996 to 0.992, but the new-size score from 0.592 to
  0.376 ([table](results/cv/feature_groups.md)).

### How far to trust these numbers

- The 3 HP test has 14 recordings, and only one is healthy. Zero false alarms means none in 29
  windows of that one recording.
- The same damaged bearings appear at every load, so the new-load score says little about a different
  bearing. The new-size score is the more honest guide.

## How it works

```mermaid
flowchart TB
    subgraph offline ["Training"]
        raw["CWRU recordings"] --> check["Verify file, sampling rate and RPM"]
        check --> split["Split by whole recording"]
        split --> train["Tune and train"]
        train --> test["One-time test on 3 HP"]
        test --> results[("results/")]
        train --> model[("Saved model")]
    end
    subgraph online ["Serving"]
        signal["Vibration signal and RPM"] --> dash["Streamlit dashboard"]
        dash -->|HTTP| api["FastAPI service"]
        api --> dsp["Condition signal, compute features"]
        dsp --> predict["Class probabilities"]
        predict --> alert["Alert: Normal, Watch or Alarm"]
        alert -->|diagnosis and evidence| dash
    end
    model --> predict
    results --> dash
```

Training and serving use the same feature code, so they cannot drift apart.

1. **Condition the signal.** Resample to 12 kHz, low-pass at 5 kHz and remove the sensor offset.
2. **Compute features** for each 0.34 s window: waveform shape, spectrum, and the envelope spectrum
   at the frequencies where bearing damage shows ([list](docs/features.md)). A damaged part is struck
   at a steady rate set by shaft speed. Each strike makes the housing ring, and the envelope (band-pass
   at 1–5 kHz, then Hilbert transform) recovers that rate.
3. **Classify** each window with logistic regression.
4. **Decide on an alert.** An alarm needs 3 of the last 5 windows at 0.8 fault probability or more.
   That takes about 1.0 s, where a single window would take 0.34 s, but one odd window cannot call out a
   technician ([trade-off](docs/alerts.md)). The states are not ISO 10816/20816 severity zones.

### Guarding against misleading scores

- **No leakage.** Splits are by whole recording, and the code refuses a split that shares one.
- **One look at the test set.** Settings were committed before the 3 HP test, and `make evaluate`
  refuses to run twice.
- **No shortcuts.** Healthy files were recorded at 48 kHz and faulty files at 12 kHz. All signals are
  therefore conditioned the same way, and `make shortcuts` checks that recording details alone
  cannot predict the label.
- **Shuffled labels score at chance:** 0.215 on average, against 0.992 with the real labels
  ([file](results/tuning/label_shuffle.json)).

## Quickstart

```
git clone https://github.com/VivaanTheDeveloper/industrial-ai-predictive-maintenance.git
cd industrial-ai-predictive-maintenance
```

### With Docker

```
docker compose up --build
```

Open http://localhost:8501 and upload a `.mat` or `.csv` recording. The served model is in this
repository. Sample signals are not, because they are CWRU data; to add them, run `make setup`,
`make data` and `make demo-data` first.

| Image | Download size | Size on disk |
|---|---|---|
| API | 179 MB | 794 MB |
| Dashboard | 266 MB | 1.2 GB |

Sizes are from `docker images` on Docker 29.10.2.

### Without Docker

Needs [uv](https://docs.astral.sh/uv/) and GNU Make.

```
make setup
make data
make demo-data
make serve
```

Then run `make dashboard` in a second terminal.

### Reproduce the models

```
make features
make train
```

`make train` retrains all four models with the frozen settings and fails if any of them does not repeat
its recorded test predictions exactly. It also updates the commit ID in the saved model's `metadata.json`. The earlier steps (`make cv`, `make cv-cnn`, `make tune`) are
listed in the [Makefile](Makefile); tuning takes hours.

## API

Interactive documentation is at http://127.0.0.1:8000/docs.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status and model version |
| `GET /model/info` | Classes, features, training summary and test scores |
| `POST /predict` | Diagnose a signal sent as JSON: `signal` (g), `fs` (Hz), `rpm` |
| `POST /predict/file` | The same for a `.mat` or one-column `.csv` file |

The signal must be drive-end acceleration, sampled at 12 kHz or faster and at least one window long.

| Time for one window | Median | 95th percentile |
|---|---|---|
| Features and model | 7.0 ms | 8.0 ms |
| Request to the API | 15.0 ms | 16.2 ms |

Measured on an Intel i5-11400H laptop, without Docker ([details](results/latency.json)).

## Dashboard

| Page | Shows |
|---|---|
| Machine status | State, likely fault, confidence, evidence and suggested action |
| Signal explorer | Envelope spectrum with the defect frequencies marked, waveform and spectrum |
| Live monitoring | A recording replayed window by window, with the state changing as it goes |
| Model report | Test scores and confusion matrices, read from `results/` |
| About | Scope and limits |

## Data

The [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) publishes recordings
from a motor test rig with faults made on purpose. This project uses 56 of them: healthy bearings and
three fault types in three sizes, at four loads. `make data` downloads them and checks each one.

Checking the files, rather than trusting their descriptions, turned up several problems: healthy
recordings at a different sampling rate, a file holding a copy of another recording, and one wrong
shaft speed. They are described in [data/README.md](data/README.md).

## Where it started

This extends *Vibration Signal Analysis for Fault Detection in Rotating Machinery*, a MATLAB course
project I did in a team of four. It simulated healthy, unbalanced and faulty-bearing signals and told
them apart with the FFT, envelope analysis, RMS and kurtosis.

<!-- TODO: link to the MATLAB project -->

| MATLAB project | This project |
|---|---|
| Simulated signals | Real recordings; the simulator is now used for tests ([figure](results/dsp_reproduction.png)) |
| Reading plots and two statistics | 32 features and four trained models, with the old rule kept as a baseline |
| No test on unseen conditions | Tests on a new load and on a new fault size |
| Scripts and figures | API, dashboard, Docker and automated tests |

## Limitations

- One test rig and a few damaged bearings, with one recording per fault and load.
- Faults were machined into the bearings. Natural wear may look different.
- 0.014" faults are the weak spot. At that size, outer-race faults show no clear peak at their
  expected frequency.
- Confidence is the model's own estimate, and it can be high when the fault type is wrong.
- The API has no login, so it accepts connections from the same computer only.

## Roadmap

- **Phase 2:** imbalance and misalignment, using a second dataset such as MaFaulDa, and transfer
  between machines.
- **Phase 3:** remaining useful life, which needs run-to-failure data such as NASA C-MAPSS or IMS.
- **Later:** automatic choice of the envelope band (kurtogram), and running on an edge device next to
  the machine.

## Development

```
make lint
make test
```

Tests use synthetic signals, so they need no download. They fail if coverage of `src/pdm` drops below
80%. Decisions and their reasons are in [docs/decisions.md](docs/decisions.md).

| Folder | Contents |
|---|---|
| `src/pdm/` | Data loading, signal processing, features, models, alerts, inference |
| `api/`, `dashboard/` | The service and its user interface |
| `configs/` | All settings, including the frozen final models |
| `results/` | Generated metrics and figures: the source of every model score above |
| `docs/`, `notebooks/` | Explanations and data exploration |
