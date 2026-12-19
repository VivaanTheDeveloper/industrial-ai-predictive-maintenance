| model | cv_new_load | test_new_load | gap_new_load | cv_new_size | test_new_size | lolo_mean | lolo_std | test_10class | test_fault_vs_normal | test_false_alarm_rate | test_missed_fault_rate | test_recording_accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 RMS + kurtosis rule | - | - | - | - | - | - | - | - | 1.000 | 0.000 | 0.000 | - |
| B1 Most frequent class | 0.168 | 0.167 | 0.002 | 0.148 | 0.144 | 0.168 | 0.002 | 0.018 | 0.481 | 1.000 | 0.000 | 0.500 |
| B1 Logistic regression | 0.992 | 0.982 | 0.010 | 0.742 | 0.750 | 0.988 | 0.005 | 0.990 | 1.000 | 0.000 | 0.000 | 1.000 |
| M1 Random forest | 0.994 | 0.980 | 0.014 | 0.682 | 0.701 | 0.994 | 0.008 | 0.969 | 1.000 | 0.000 | 0.000 | 1.000 |
| M2 XGBoost | 0.987 | 0.972 | 0.015 | 0.687 | 0.693 | 0.992 | 0.012 | 0.979 | 1.000 | 0.000 | 0.000 | 1.000 |
| M3 1D CNN | 1.000 | 0.999 | 0.001 | 0.589 | 0.504 | 1.000 | 0.001 | 0.998 | 1.000 | 0.000 | 0.000 | 1.000 |
