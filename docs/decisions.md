# Decisions

The choices that shaped this project, with the reason for each.

## Evaluation protocol

- **The 3 HP test set is scored once,** after every model is frozen. Development uses cross-validation on 0, 1 and 2 HP only.
- **Cross-validation folds are whole loads,** because each load has only one healthy recording. No other grouping puts healthy data in every fold.
- **A second test leaves out a fault size.** The same damaged bearings appear to be recorded again at each load, so a new load does not test a new fault.
- **The final model is picked on the new-fault-size score** when new-load scores are too close to separate, because those are near the ceiling for every model.
- **0.028" faults are left out.** CWRU says they use NTN-equivalent bearings, not SKF, and there are no outer-race files at that size.
- **Outer-race positions are merged** in the four-class task. The ten-class task uses 6 o'clock only.
- **The RMS and kurtosis rule is scored as fault against normal only,** with limits refitted on training data. Two level statistics cannot name a fault type.
- **The defect search band is ±0.5%,** not the usual ±2%, so neighbouring defect frequencies are easier to tell apart.

## Data and signals

- **Normal files are 48 kHz, decided from the signal,** not from file names; `make data` repeats the check. Evidence is in [data/README.md](../data/README.md).
- **Channels are selected by file ID,** because `99.mat` also holds a copy of recording 98.
- **The manifest is parsed from the official tables,** not typed by hand, because the 12 kHz and 48 kHz tables are easy to mix up.
- **A recorded RPM is replaced only when the signal disagrees by more than 5 RPM.** This affects `158.mat` alone.
- **Two resonance settings in `synthetic.py` are fitted,** because the DSP report does not state them. They were chosen to match its bearing RMS and kurtosis.
- **Filter fingerprint and sensor offset are removed from every recording.** `make shortcuts` checks this and saves `results/shortcut_checks.json`.
- **Demo samples are cut locally from 3 HP recordings** and not committed, because CWRU's redistribution terms are not confirmed. A clean clone needs `make data` and `make demo-data` first.

## Models

- **EDA leaves out the 3 HP recordings,** so the test set cannot influence feature choices. Findings are at the top of [01_eda.ipynb](../notebooks/01_eda.ipynb).
- **Narrowing the defect band did not separate 3 x BPFO from 2 x BPFI.** Slip pushes the two peaks together, so `bpfi_h2` stays ambiguous. See [docs/features.md](features.md).
- **The fault-size test also holds out the load,** because Normal has no fault size and must be split by recording.
- **B0 prefers a limit midway between Normal and fault windows** when several limits score equally on training data.
- **CNN windows are scaled to unit level,** so it cannot use loudness, the easiest clue for Normal.
- **CNN training length is chosen on an inner training load,** then a new network is trained on all training loads. The evaluation fold is never used.
- **CNN scores are averaged over 3 seeds,** because its new-size score varies with the seed.
- **Final model: logistic regression** on 4096-sample windows with loudness-free features. Reasons and doubts are in [model_choice.md](model_choice.md).
- **Frozen settings** are in `configs/final_models.json`. `make evaluate` uses them once on 3 HP and refuses to run twice.
- **Final-test headline is seed 42,** the model that gets saved. The range over three seeds is reported next to it.
- **The 3 HP test has been used.** No model, feature or setting may be changed in response to it. Findings are in [final_results.md](final_results.md).
- **Saved models are trained on 0, 1 and 2 HP only,** so the test scores describe the model that is served. `make train` fails if a saved model does not repeat its test predictions.

## Alerts, API and dashboard

- **Only the logistic regression file is committed** (about 3 KB), so the demo can run from a clean clone.
- **Alert settings were fixed on 0, 1 and 2 HP** and committed (`c65f130`) before they were run on 3 HP. Trade-off and limits are in [alerts.md](alerts.md).
- **A saved model carries its own signal settings,** so editing the config cannot change what it receives. Alert settings stay in the config.
- **Flat stretches are refused.** Without this check a dead sensor was reported as a healthy machine.
- **Alarms state whether the envelope spectrum agrees** with the model, because ball faults and 0.014" outer-race faults show no clear peak.
- **The API keeps no state between requests.** The alert state covers the windows of one request.
- **The dashboard never loads the model.** It uses `pdm.dsp` only to draw plots.
- **Live monitoring is a replay:** the API analyses the whole signal once, and the page reveals the windows in order.
- **The dashboard and API are reachable from this computer only,** in Docker too, because the API has no login.
- **Images leave out PyTorch, XGBoost and matplotlib.** Serving never loads them, and XGBoost pulls in a large NVIDIA library on Linux.
- **Docker reads demo samples from `data/demo`,** and `.dockerignore` lists what may be sent, so CWRU data cannot end up in an image.
- **CI also builds and checks both images** with `docker/smoke_test.py`.
- **The dashboard shows times in the viewer's zone,** because containers run on UTC.

## Tooling

- **Config validated with Pydantic:** a misspelled or impossible setting fails on load instead of silently changing an experiment.
- **Exact pins plus `uv.lock`:** the same versions install on this machine and in CI.
- **CPU-only torch index:** PyPI's Linux builds bundle CUDA, which would bloat CI and Docker.
- **One test runs every stage on synthetic data,** from raw files to saved models, including the rule that the final test runs once. No source file is left out of the coverage figure, and `make test` fails below 80%.
