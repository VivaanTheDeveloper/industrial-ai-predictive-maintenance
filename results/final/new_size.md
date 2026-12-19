| model | macro_f1_mean | macro_f1_std | macro_f1_worst_fold | false_alarm_rate | missed_fault_rate | recall_ball | recall_inner_race | recall_normal | recall_outer_race | recording_accuracy | recordings | windows | seed_min | seed_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 Most frequent class | 0.144 | 0.031 | 0.100 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.438 | 16 | 945 | 0.144 | 0.144 |
| B1 Logistic regression | 0.750 | 0.232 | 0.426 | 0.000 | 0.003 | 0.966 | 0.716 | 1.000 | 0.675 | 0.812 | 16 | 465 | 0.750 | 0.750 |
| M1 Random forest | 0.701 | 0.246 | 0.368 | 0.000 | 0.003 | 0.989 | 0.652 | 1.000 | 0.581 | 0.750 | 16 | 945 | 0.651 | 0.702 |
| M2 XGBoost | 0.693 | 0.240 | 0.355 | 0.000 | 0.053 | 0.931 | 0.489 | 1.000 | 0.778 | 0.812 | 16 | 465 | 0.662 | 0.752 |
| M3 1D CNN | 0.504 | 0.110 | 0.376 | 0.000 | 0.000 | 1.000 | 0.365 | 1.000 | 0.044 | 0.438 | 16 | 945 | 0.504 | 0.564 |
