# Edge detector

The local check's detector (`edge/detector.py`) raises early alarms for
faults visible in a service's raw metrics. It does not try to cover other
faults; those are found by routine rounds and escalation.

Artifact: `results/edge_detector_s15.joblib` (`{"detector", "manifest"}`; the
manifest records scope, features, alarm settings, thresholds, the selection
table and source hashes). Built by:

```bash
python -m scripts.train_detector
```

Code: features and alarm layer in `edge/detector.py`; training data, labels
and alarm selection in `edge/detector_training/`.

## Scope

Per fault type, how well the best single raw metric separates fault windows
from normal ones (AUROC of the faulty service's window mean, z-scored against
its own pre-fault baseline; train and validation episodes):

| fault type | AUROC | in scope (>= 0.8) |
|---|---:|---|
| cpu_load | 1.000 | yes |
| network_delay | 0.689 | no |
| network_loss | 0.670 | no |

Only `cpu_load` is in scope. Network fault windows, and windows next to them,
are dropped from training and evaluation, never labelled normal.

## Detector

- **Input**: one 60 s window of the 7 raw metrics per service, every De = 15 s.
- **Features**: mean, std, max |z| and slope of the samples z-scored against
  a rolling baseline (median and MAD of the previous 600 s of window means,
  scale floored at 10% of the global scale; the global baseline during the
  first 180 s), the change from the previous window, and the same statistics
  against the global baseline.
- **Model**: one random forest shared by all services (50 trees, depth 8);
  positives are CPU fault windows, negatives normal windows.
- **Alarm layer**: an alarm rises when 2 of the last 3 scores exceed the
  service's threshold (95th percentile of held-out normal scores, at least
  0.5) and clears below the 80th percentile (at least 0.25). The floors are
  needed because held-out normal scores are almost always exactly 0.
- **Selection**: percentiles and persistence chosen on held-out training
  scores, at most 3 false alarms per hour of normal operation; maximize
  detected fault periods, then fewer false alarms, then lower delay.

## Validation results

Episodes 11, 13, 14, 17: 9 of 9 CPU fault periods detected on the right
service, first alarm on average 15 s after onset; 0.75 false-alarm ticks per
hour of normal operation; 0 of 47,802 healthy service windows flagged; 2.3%
of 387 CPU fault windows missed. In the deployment one check takes a median
6 ms per node.

Caveats: the numbers are small (9 CPU periods), the faults are
in-distribution (CPU injections on the same services), and zero false alarms
on a few hundred ticks is not a proven low rate.

## Network-fault detector study

Question: can a second detector, trained on network faults with the same
features and code, raise useful early alarms? The design and acceptance
criteria were fixed before any network result was seen:

- a second forest with network fault windows as positives; the CPU detector
  unchanged; a service alarms when either detector does;
- its alarm selected on held-out training scores, at most 2 false alarms per
  hour (leaving room in the overall 3 per hour);
- accepted if, on validation, (1) CPU results are unchanged, (2) combined
  false alarms are at most 3 per hour, and (3) at least 1/3 of network fault
  periods get an alarm on the faulty service within 60 s of t_f (60 s is the
  mean wait for a routine round at Tr = 120 s).

Result (`scripts/network_detector_study.py` ->
`results/network_detector_study.json`): **not adopted**.

- No alarm setting met the 2 per hour cap even on held-out training scores
  (best: 22 per hour).
- Criterion 2 fails: 27.4 combined false-alarm ticks per hour on validation
  (CPU detector alone: 0.75).
- Criterion 3 passes as written (13 of 18 periods) only because the alarm
  was already on before the fault: the network detector fires in 33% of CPU
  fault windows and stayed on from the same service's previous fault. Counting
  only alarms that rise during the fault (a check added after seeing the
  result): 3 of 18, none from fault evidence before a routine round would
  have found it.

So the raw metrics do not support a local network alarm at the false-alarm
cap. Network faults are found by routine rounds and escalation; the detector
being limited to metric-visible faults is a stated limitation.
