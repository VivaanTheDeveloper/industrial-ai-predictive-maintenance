# Alerts

The model gives a fault probability every 0.34 s. `src/pdm/alerts.py` turns that into a state.
Settings are in `configs/default.yaml`.

| Change | Rule |
|---|---|
| Normal to Watch | One window at 0.5 or more |
| To Alarm | 3 of the last 5 windows at 0.8 or more |
| Back to Normal | 5 windows in a row below 0.2 |

- **Persistence** (3 of 5) stops one odd window from calling out a technician. It costs time.
- **Hysteresis** (clear at 0.2, not at 0.5) stops the state flickering when the probability hovers
  around one limit.

The states are not ISO 10816/20816 severity zones. Those use vibration velocity in mm/s on defined
machine classes; CWRU gives acceleration in g.

## What persistence costs and gains

Each simulated run joins a healthy recording to a faulty one at the same load. Settings were fixed
on 0, 1 and 2 HP ([table](../results/alerts/persistence_0_to_2hp.md)) before 3 HP was looked at
([table](../results/alerts/persistence_3hp.md)). At 3 HP, with fault sizes seen in training:

| Rule | Delay to alarm | Healthy runs with an alarm | Alarms per strong knock |
|---|---|---|---|
| 1 of 1 | 0.341 s | 0 | 1.000 |
| 2 of 3 | 0.683 s | 0 | 0.000 |
| **3 of 5** | 1.024 s | 0 | 0.000 |
| 5 of 8 | 1.707 s | 0 | 0.000 |

- **CWRU alone shows only the cost.** Its healthy recordings never come close to an alarm, so there
  are no false alarms to remove.
- **The gain appears only with a simulated knock** added to healthy windows, at 30 times their RMS.
  With a knock of 10 times RMS, no rule alarms. The knock is synthetic, and the larger size was
  added after the smaller one had no effect.
- **2 of 3 would do equally well on this evidence, and faster.** 3 of 5 is a cautious judgement for a
  real machine, where odd windows may come in pairs. The data does not prove it is better.
- These delays are for a fault that appears at full strength. Real damage grows slowly.

## Evidence in the message

An alarm says whether the envelope spectrum agrees with the model, for example "Envelope peak at
0.998 x BPFI". A peak counts as clear at 15 times the background or more.
On 0, 1 and 2 HP ([table](../results/alerts/evidence_0_to_2hp.md)):

- Inner-race faults, and 0.007" and 0.021" outer-race faults, all show a clear peak.
- **Ball faults and 0.014" outer-race faults do not.** Their own peak stays below 4 times the
  background in 1 s of signal. This probably explains why models fail to name 0.014" outer-race
  faults when that size is missing from training: the usual sign is not there.

In those cases the message says the fault type is less certain.
