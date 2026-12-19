# Features

`make features` writes `data/processed/features.csv`: one row per window, with 32 features. Training
and the API both use `compute_features` in `src/pdm/features/build.py`, so they cannot differ.

## Before any feature is computed

Every recording goes through the same steps (`src/pdm/dsp/conditioning.py`):

1. Resample to 12 kHz if needed.
2. Low-pass: unchanged up to 5 kHz, removed above 5.4 kHz.
3. Remove the constant offset.

Steps 2 and 3 exist because Normal and fault files were recorded differently. Without them a model
could recognise the recording setup instead of the fault. `make shortcuts` checks this and saves the
result in `results/shortcut_checks.json`.

Recordings are then cut into 2048-sample windows (about 0.17 s, or 5 shaft turns). Training windows
overlap by 50%. Evaluation windows never overlap.

## Time domain (9)

x is the window, and |x| its absolute value.

| Feature | Definition | What it responds to |
|---|---|---|
| `rms` | √mean(x²) | Overall vibration level |
| `peak` | max \|x\| | Largest single impact |
| `peak_to_peak` | max x − min x | Full swing |
| `kurtosis` | 4th standardised moment | Spikiness: 1.5 for a sine, 3 for Gaussian noise |
| `skewness` | 3rd standardised moment | Asymmetry between peaks and troughs |
| `crest_factor` | peak ÷ RMS | Peaks relative to level |
| `shape_factor` | RMS ÷ mean \|x\| | Waveform shape |
| `impulse_factor` | peak ÷ mean \|x\| | Like crest factor, more sensitive to impacts |
| `clearance_factor` | peak ÷ (mean √\|x\|)² | Most sensitive to isolated impacts |

Mean and standard deviation are left out. The mean is a sensor offset that differs between Normal
and fault files, and once it is removed the standard deviation equals the RMS.

## Frequency domain (12)

Computed from the power spectrum below 5 kHz.

| Feature | Definition |
|---|---|
| `spectral_centroid` | Average frequency, weighted by power |
| `spectral_spread` | Standard deviation around the centroid |
| `spectral_entropy` | 0 for a single tone, 1 for flat noise |
| `band_<low>_<high>` | Share of power in 0–0.5, 0.5–1, 1–2, 2–3, 3–4 and 4–5 kHz |
| `shaft_1x`, `shaft_2x`, `shaft_3x` | Amplitude in g at 1, 2 and 3 times shaft speed |

Bands are shares, not absolute energy, so level is described by `rms` alone.

## Envelope domain (11)

The signal is band-passed to 1–5 kHz, its envelope is taken with the Hilbert transform, and the
envelope's spectrum is measured at each defect frequency. Values are amplitude divided by the median
background, so 1 to 3 is ordinary noise.

| Feature | Frequency |
|---|---|
| `bpfi_h1` to `bpfi_h3` | Inner-race defect frequency and harmonics |
| `bpfo_h1` to `bpfo_h3` | Outer-race defect frequency and harmonics |
| `bsf_h1`, `bsf_h3` | Ball spin frequency |
| `bsf2_h1` to `bsf2_h3` | Twice the ball spin frequency |

`bsf_h2` is left out because it is the same frequency as `bsf2_h1`. Frequencies are calculated from
each recording's own speed.

### Known limits

- **`bpfi_h2` is ambiguous.** 2×BPFI and 3×BPFO are 0.7% apart, and slip moves the real peaks even
  closer, so a strong outer-race fault also raises `bpfi_h2`. No search band separates them
  reliably. Use `bpfi_h1` and `bpfo_h1` as evidence for a person.
- **Windows are short.** A 2048-sample window has 5.9 Hz frequency bins, wider than the ±0.5% search
  band, so the search uses one bin either side. Normal recordings have a peak at 4x shaft speed that
  partly spills into `bpfo_h1`.

## What each final model uses

Tuning compared three feature sets and two window lengths (`src/pdm/features/sets.py`). The choices
are in `configs/final_models.json`.

| Model | Window | Features |
|---|---|---|
| Logistic regression (served) | 4096 samples | 32: the list above without the six loudness features, plus six comparisons |
| Random forest | 2048 samples | 38: the list above plus six comparisons |
| XGBoost | 4096 samples | 38: the list above plus six comparisons |
| 1D CNN | 2048 samples | The conditioned waveform, scaled to unit level |

- **Loudness features:** `rms`, `peak`, `peak_to_peak` and `shaft_1x` to `shaft_3x`.
- **Comparisons:** `rel_<a>_<b>` is the log ratio between two defects' strengths over three
  harmonics, and `rel_<a>_<b>_h1` is the same for the first harmonic only. The pairs are BPFI
  against BPFO, BPFI against ball, and BPFO against ball.

## Labels

- `label`: normal, inner_race, ball or outer_race, with all outer-race positions merged.
- `label10`: normal plus each fault type and size. It is empty for outer-race faults at 3 and 12
  o'clock, which are not part of the 10-class task.

## Splits

All splits are by whole recording (`src/pdm/splits.py`) and are refused if a recording appears on
both sides.

| Split | Train | Evaluate | Used for |
|---|---|---|---|
| Cross-validation | Two of 0, 1, 2 HP | The third | Tuning and model selection |
| Final test | 0, 1, 2 HP | 3 HP | Once per model, in M7 |
| Leave one load out | Three loads | The fourth | Robustness, after the final test |
| Leave one fault size out | Other sizes at other loads, plus Normal | Unseen size and load, plus Normal | Whether a new fault is recognised |
