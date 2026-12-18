# Data: CWRU bearing recordings

Source: [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter).
The raw files are not in this repo. To download them (187 MB) and check every one against
[manifest.csv](manifest.csv):

```
make data
```

This skips files you already have, retries failed downloads, and checks each file's SHA-256,
length, sampling rate and RPM. If the script cannot reach the site, save each `source_url` from the
manifest as `data/raw/<file_id>.mat` and run `make data` again.

## What is used

56 recordings: the Normal baseline plus the **12 kHz drive-end fault** set, drive-end accelerometer.

| Class | Recordings per load | Fault sizes | Notes |
|---|---|---|---|
| Normal | 1 | none | |
| Inner race | 3 | 0.007", 0.014", 0.021" | |
| Ball | 3 | 0.007", 0.014", 0.021" | |
| Outer race | 7 | 0.007", 0.014", 0.021" | 3, 6 and 12 o'clock; 0.014" has 6 o'clock only |

Loads are 0, 1, 2 and 3 HP (nominally 1797, 1772, 1750 and 1730 RPM). The 0.028" faults are left
out: CWRU says they use NTN-equivalent bearings, not SKF, and there are no outer-race files.

## What we found in the files

**1. Normal recordings are 48 kHz; fault recordings are 12 kHz.** CWRU's procedures page mentions
48 kHz only for drive-end faults, so this was tested from the signals. A shaft produces peaks at
whole multiples of its speed. Read as 12 kHz, the Normal files have strong peaks at 0.25x, 0.5x,
0.75x and 1.25x shaft speed, where a real machine has nothing:

| Files | Quarter-order peaks vs background, if read as 12 kHz |
|---|---|
| 4 Normal | 15.9 to 27.4 times |
| 52 fault | 1.8 times at most |

Read as 48 kHz, the peaks fall on whole multiples and match the listed speeds within 2 RPM. Normal
files are therefore resampled to 12 kHz with an anti-aliasing filter (`resample_poly`). Otherwise a
model could learn the sampling rate instead of the fault. The test is in `pdm/data/rate_check.py`.

**2. `99.mat` (Normal, 2 HP) also contains an exact copy of `98.mat` (Normal, 1 HP).** Its variables
come first, so a loader that takes the first `*_DE_time` gets the wrong recording. Ours selects by
file ID. No other recordings were found to share a segment.

**3. `98.mat` and `99.mat` have no RPM.** The nominal 1772 and 1750 are used. The signals imply
1771.3 and 1749.1.

**4. `158.mat` (OR007@12, 1 HP) appears to have the wrong speed.** It records 1773 RPM, but its
shaft harmonics imply 1797, which is the 0 HP speed, and its outer-race defect frequency agrees. All
other recorded speeds are within 2 RPM of the signal. The manifest uses 1797, so defect frequencies
are computed correctly, and keeps CWRU's 1 HP label. It is a training file, so the 3 HP test set is
not affected.

**5. Normal at 0 HP is short:** about 5 seconds. Every other recording is about 10 seconds.

**6. Possible clipping:** `234.mat`, `236.mat` and `237.mat` (OR021@6) reach the same maximum of
6.65 g for one or two samples each, which suggests the recorder's limit.

## Manifest columns

| Column | Meaning |
|---|---|
| `file_id`, `name` | CWRU file number and name |
| `label`, `fault_size_in`, `or_position` | Class, fault diameter in inches, outer-race clock position |
| `load_hp` | Motor load from the official table |
| `rpm`, `rpm_source` | Speed used, and where it came from: the `file`, the `nominal` table value, or the `signal` itself |
| `rpm_estimated` | Speed worked out from the signal's shaft harmonics |
| `fs`, `n_samples` | Original sampling rate and length, before resampling |
| `size_bytes`, `sha256`, `source_url` | For download and verification |
| `notes` | Anything unusual |

`make manifest` rebuilds the file from the official tables.
