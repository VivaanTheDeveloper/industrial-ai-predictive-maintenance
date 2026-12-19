# Choosing the final model

**Choice: logistic regression on 4096-sample windows, using features that ignore loudness.** It was
made on 0, 1 and 2 HP only, and committed before the 3 HP test was run. Test results are in
[final_results.md](final_results.md).

Numbers below come from [finalists.md](../results/tuning/finalists.md) and
[label_shuffle.json](../results/tuning/label_shuffle.json).

| Model | New load | New fault size | New fault size, cautious |
|---|---|---|---|
| Logistic regression | 0.992 | **0.742** | 0.654 |
| XGBoost | 0.987 | 0.687 | **0.683** |
| Random forest | 0.994 | 0.682 | 0.621 |
| 1D CNN | **1.000** | 0.589 | 0.565 |

All scores are macro-F1. The first two columns are averages over three seeds.

## The rule

Fixed in code (`src/pdm/models/tune.py`) before any tuning score was seen: keep models within 0.01 of
the best new-load score, then take the highest new-fault-size score. New-load scores are near the
ceiling for every model, so they cannot separate them.

## How sure is this choice?

Not very. The cautious column chooses settings on two fault sizes and scores the third, so it is not
flattered by picking the best of many trials. There XGBoost is ahead. With three fault sizes and a
few damaged bearings, the data cannot settle which is better. The rule was kept because changing it
after seeing the scores would be choosing the answer.

Logistic regression also has practical advantages: each prediction can be traced to its features, it
gives the same result on every run, and it has few parameters.

## Why these settings

- **4096 samples (0.34 s).** Frequency bins are half as wide, so nearby defect frequencies are easier
  to tell apart. For all three feature-table models the average trial was better than at 2048 samples.
- **No loudness features.** RMS, peak and shaft amplitudes grow with fault size, so limits learned
  on one size can be wrong for another.
- **Comparisons between defect frequencies**, such as BPFI strength against BPFO strength.

## Known weakness

No feature-table model names a 0.014" outer-race fault correctly when that size is missing from
training ([recall by size](../results/tuning/finalists_new_size_recall.md)). The faults are still
detected; the type is wrong. A likely reason is that these recordings show no clear peak at the
outer-race frequency ([alerts.md](alerts.md)).

## Sanity check

With labels shuffled between recordings, macro-F1 falls to 0.215 on average over 20 shuffles (highest
0.297), against 0.992 with the real labels. The evaluation itself does not leak.
