# Final test on 3 HP

Run once, on 2026-12-19, with settings frozen beforehand in commit `516d5fc`. Nothing was changed
afterwards in response to these scores. Tables are in [results/final](../results/final) and
[comparison.md](../results/comparison.md); saved models repeat these predictions exactly
(`make train` checks this).

| Model | New load, cross-validation | **New load, 3 HP** | New fault size, 3 HP | Leave one load out |
|---|---|---|---|---|
| Logistic regression (chosen) | 0.992 | **0.982** | 0.750 | 0.988 ± 0.005 |
| Random forest | 0.994 | 0.980 | 0.701 | 0.994 ± 0.008 |
| XGBoost | 0.987 | 0.972 | 0.693 | 0.992 ± 0.012 |
| 1D CNN | 1.000 | 0.999 | 0.504 | 1.000 ± 0.001 |

All scores are macro-F1. Test scores are for seed 42; cross-validation scores average three seeds.

## What it shows

- **A new load is nearly solved.** No model raised a false alarm or missed a fault at 3 HP, and every
  recording was named correctly by majority vote.
- **Every wrong window comes from a 0.014" fault:** recordings `IR014_3` and `OR014@6_3`, called
  "ball". This is the size that tuning had already flagged as hardest.
- **A new fault size is not solved.** Logistic regression names 13 of 16 recordings correctly. The
  faults are nearly always detected, but the type is often wrong.
- **The CNN is best on a new load and worst on a new fault size.** This fits a network that learns
  these particular damaged bearings well, rather than what each fault type has in common. That
  explanation was not tested.
- **The RMS + kurtosis rule also scores 1.000 at fault against Normal.** In this dataset, detecting a
  fault is easy. What the models add is naming it.

## How far to trust it

- The 3 HP test has 14 recordings, only one of them Normal. Zero false alarms means zero in 29
  windows of one healthy recording (59 for models with shorter windows).
- The same damaged bearings appear at every load, so the new-load score says nothing about a
  different bearing. The new-fault-size score is the more honest guide to that.
- Logistic regression was chosen before this test. The CNN's higher score here does not change the
  choice: switching now would be selecting a model on the test set.
- Leave-one-load-out reuses settings tuned on 0, 1 and 2 HP, so those three folds are slightly
  optimistic.
