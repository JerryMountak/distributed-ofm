# Models

All choices below were made on the train and validation splits; the test
split was not used. Validation = TrainTicket episodes 11, 13, 14, 17.

| model | built by | file |
|---|---|---|
| edge projector + cloud fusion/head | `scripts/train_dofm.py` (`configs/train_dofm.json`) | `results/dofm_model.pt` |
| validation table (every level and condition) | same | `results/dofm_validation.json` |
| uncertain threshold | `scripts/select_uncertain.py` | `results/dofm_uncertain.json` |
| level cap and Exp 2 fixed levels | `scripts/select_level.py` | printed; set in `configs/` |
| edge detector | `scripts/train_detector.py` | `results/edge_detector_s15.joblib` ([edge_detector.md](edge_detector.md)) |
| original OFM, for reference | earlier pipeline (git tag `original-ofm-pipeline`) | `results/ofm_reference.pt` |

## Edge items

Metrics: Mantis embedding of the service's z-normalized 60 s window of 7 raw
metrics.

Logs and traces (`edge/features.py`): per service and window a few
statistics, each sent as a z-score against the service's own previous 10 min
(mean/sd) and 30 min (median/MAD), both ending one window before the current
one, plus flags for which z-scores exist. A service silent for 30 min sends
no item.

| item | statistics |
|---|---|
| log (20 values) | lines, error lines, distinct templates, MiniLM severity max/mean |
| trace (64 values) | own spans: count, self-latency mean/max, duration mean/max, errors, transit mean/max, orphans, paths; callers' view: calls, latency mean/max, gap mean/max, errors |

Severity is the highest cosine similarity of a log template's MiniLM
embedding to a fixed list of failure phrases. MiniLM runs once per new
template; the edge caches the result. Each edge keeps 60 min of per-service
statistics (a few KB).

Why deviations: an earlier version sent a MiniLM embedding of each service's
log text and a per-path trace vector. Both identified the service (a linear
probe on healthy windows: 100%), and root-cause services differ between
splits, so the model learned which services failed in training: with logs
and traces, root-cause ranking was worse than with metrics alone (validation
MRR 0.70 vs 0.78). The deviation items carry little identity (probe: logs
10%, traces 44%, chance 8%). In 5-fold episode cross-validation on
train + validation, all modalities beat metrics only in every fold (RCA MRR
0.85 vs 0.79). Variants tried (MiniLM drift/novelty instead of severity,
node-local traces only, dropout 0.3) were within fold noise; severity was
kept for a simple edge implementation.

## Edge projector and cloud model

`training/dofm_model.py`. Edge: features -> modality projector -> shared
nested projector (256 values; every prefix is usable on its own) -> prefix
-> quantization. Cloud: zero-padded prefixes for every (service, modality)
with an availability mask and item ages (in units of Tr) -> per-feature gate
over modalities -> one head with anomaly class, detection and root-cause
service outputs. Absent items are masked.

Training samples, per item, a (length, bits) level from the 24 the
controller can choose, whether the item is available (whole rows
metrics-only, single log/trace items dropped) and its age (fresh, or the item
from one Tr earlier). Checkpoint selection, fixed before training: the epoch
with the best mean validation joint score, (macro-F1 + RCA MRR) / 2, over all
modalities at full width, metrics only at full width, and the training
sampling distribution. Best epoch 35 of 40, 17 min on 8 CPU threads.

## Validation results

Full input (all modalities, (256, 32), fresh) against the original OFM model
(stride-60 training, all-spans trace features):

| | macro-F1 | RCA MRR | RCA@1 | healthy declared | faulty missed |
|---|---:|---:|---:|---:|---:|
| original OFM | 0.759 | 0.683 | 0.577 | 0.222 | 0.295 |
| this model | 0.902 | 0.848 | 0.791 | 0.069 | 0.139 |

Selected rows (all 144 in the JSON). Mixed-age: half the items are one round
old; reuse = sent with their age, mask = dropped.

| modalities | age | length/bits | macro-F1 | RCA MRR | healthy declared | faulty missed |
|---|---|---|---:|---:|---:|---:|
| all | fresh | 8/2 | 0.896 | 0.857 | 0.067 | 0.151 |
| all | fresh | 256/32 | 0.902 | 0.848 | 0.069 | 0.139 |
| all | reuse | 256/32 | 0.897 | 0.833 | 0.077 | 0.137 |
| all | mask | 256/32 | 0.765 | 0.562 | 0.072 | 0.312 |
| metrics | fresh | 8/2 | 0.835 | 0.782 | 0.105 | 0.242 |
| metrics | fresh | 256/32 | 0.828 | 0.786 | 0.194 | 0.201 |

By modality at full input, RCA MRR: metrics 0.786, + logs 0.804, + traces
0.829, all 0.848.

## Settings chosen from these results

- **Older items are reused, not masked**: mean joint score over the 24 levels
  0.862 (reuse) vs 0.664 (mask); fresh 0.876.
- **Level cap (8, 2)**: every level's joint score is within ±0.01 (95%
  bootstrap interval) of full precision, 0.868-0.880 in every condition.
  The cap is the cheapest level within 0.01 of the best. Shorter prefixes
  than 8 values were not trained, and an (8, 2) item is 12 bytes, about 6 of
  them overhead, so there is no cheaper level. On 4 validation cases a fixed
  (8, 2) run was as successful as the controller at 1/80 of the bytes.
- **Uncertain threshold 0.28**: the lowest threshold that keeps
  round-started escalations on healthy validation windows at or below 3 per
  hour at Tr = 60 s (4.9% of healthy windows are uncertain). Of the 15.4% faulty
  windows the model calls healthy, 3.3 points become uncertain and start an
  escalation.
- **Exp 2 fixed levels**: per capacity, the best-scoring level whose full
  round meets the round deadline, or the cheapest if none does: (32, 32) at
  30 kB/s and 1 kB/s, (8, 2) at 20 B/s.

## Recovery windows

After a fault ends, about 30% of healthy validation windows in the next
minute are still declared anomalous (metrics only: 33%), and faults on one
service are about 115 s apart. This is why a diagnosed service may escalate
again only when a diagnosis names a different fault class
([architecture.md](architecture.md), escalation exit).
