# Architecture

Terms: W = window length (60 s), De = edge check interval (15 s),
Tr = cloud routine interval (60 s), t_f = fault injection time,
t_c = capacity drop time. Times are whole seconds because the data has one
metric sample per second. All settings are in `configs/dofm.json`
(`config.py` documents each field).

## Nodes and the uplink

The services of the application (27 for TrainTicket) are dealt round-robin
over three edge nodes. Every edge node talks to the cloud through one relay,
which plays the edge site's shared uplink: the capacity limit applies to the
sum of all edge traffic, and it can follow a schedule (for example a drop at
t_c). The relay keeps one queue per class and always serves the higher class
first: **alarm notices, then escalation replies, then routine round data**;
first in, first out within a class. A message being sent is not interrupted.
Requests from the cloud to the edges are not shaped.

Messages (`protocol/messages.py`) have an exact wire size: headers, payload
and quantization parameters, without the transport's framing and TCP/IP
headers. The relay shapes on that size, and edges, relay and cloud count the
same bytes. Every request and reply names its window by end time, so all
nodes encode the same interval.

## Edge items

For each (service, modality, window) an edge node builds a 256-value vector:

- metrics: the Mantis time-series encoder on the z-normalized raw window;
- logs and traces: a few statistics, each as a z-score against the service's
  own recent history (see [models.md](models.md));

then passes it through a trained projector whose prefixes are nested, keeps
the first `length` values (8, 16, 32, 64, 128 or 256) and quantizes them to
`bits` (2, 4, 8, or 32 = float32). An (8, 2) item is 12 bytes; a full
TrainTicket round (81 items) is 1,026 bytes at (8, 2) and 83,484 bytes at
(256, 32).

Trace statistics need no cross-node trace assembly: the call path and the
parent span's start time travel in the trace context, so each node computes
its own services' statistics. The callers' view of a service (calls, latency,
client-minus-server gap, errors) is computed on the callers' nodes as
mergeable sums and sent to the service's node over the edge site's local
network, not the uplink.

## Local check

Every De the detector (`edge/detector.py`, [edge_detector.md](edge_detector.md))
scores the latest raw metric window of each local service. An alarm rises
when 2 of the last 3 checks exceed the service's threshold and clears below a
lower threshold. When an alarm rises the node sends one notice (service,
score, window end), 17 bytes. The detector only covers faults visible in raw
metrics; in this data that is CPU load.

## Routine round

Every Tr the cloud sends a round request: the window end, a byte allowance
per node and a deadline (0.5 Tr later). The allowance is an equal share of
what the link can carry until the deadline. Each node answers with items of
all its services and modalities, ordered metrics first (every service's
metrics, then logs and traces), so a share too small for everything still
carries metrics for every service.

The controller (`edge/round_controller.py`) sends every item at the richest
uniform level that fits the allowance, but no richer than a level cap: the
cheapest level whose validation score is within 0.01 of the best (now
(8, 2), `scripts/select_level.py`). If even the cheapest level does not fit,
it sends items at that level in order until the allowance is used.

At the deadline the cloud diagnoses on what it holds. Routine rounds pause
while an escalation is active and resume at the next Tr after it ends; a
round already issued completes.

## Escalation

`cloud/escalation/manager.py`. An escalation starts on:

- an alarm notice, or
- a round diagnosis that declares an anomaly, or is uncertain: the verdict is
  healthy but P(anomaly) is at least a threshold chosen on validation
  (`results/dofm_uncertain.json`; at most 3 such escalations per hour of
  healthy rounds).

While active, every De the cloud requests the latest window of the suspected
services and their dependency neighbours, all three modalities, in
root-cause rank order. The dependency graph comes from training-split trace
paths; services that never appear in a training trace have no neighbours.
A request is diagnosed once: when every addressed node has replied, or at its
deadline. A new top-ranked service outside the request set, or a new alarm,
widens the set.

Exit, whichever comes first:

- stable: the same anomalous top-1 service for 3 consecutive diagnoses;
- decoy: a healthy verdict after an alarm entry;
- quiet: 3 consecutive non-anomalous (healthy or uncertain) diagnoses;
- the maximum duration, 600 s.

After a stable exit the service counts as diagnosed with its predicted fault
class. It cannot start another escalation until a diagnosis says healthy, or
names a different fault class for it. This keeps a persisting fault, or the
recovery after it, from restarting the cycle.

## Diagnosis

The cloud keeps the latest item per (service, modality) with its window end
(`cloud/evidence_store.py`). A diagnosis uses all of them; items older than
the current window are reused with their age, which the model sees (it was
trained on fresh and one-round-old items). The model outputs the fault class
(or normal), P(anomaly) and a root-cause ranking over active services.

## Comparison switches

Compared variants are flags on the same code path (`config.py`):

| flag | used in | behaviour |
|---|---|---|
| `fixed_fidelity: [L, B]` | Exp 2 | every item at length L and B bits, no controller |
| `alarm_escalation_off` | Exp 3 | notices are sent but never start or widen an escalation |
| `fixed_suspects` | Exp 4 | suspects fixed at entry: the alarming (or top-ranked) service and its neighbours, never widened |
| `periodic_full` | Exp 5 | routine rounds only, at (256, 32); no local check, no escalation |
| `live_items` | Exp 5 | edges compute items from raw telemetry instead of replaying cached items |

## Evaluation rule: correct diagnosis

A fault is diagnosed correctly at the first diagnosis that (1) uses a window
ending after t_f, (2) declares an anomaly, (3) ranks the faulty service first,
and (4) is followed by 2 more diagnoses that also do. Delay = time of that
first diagnosis minus t_f. Condition (1) keeps a diagnosis of an earlier fault
on the same service, or of a pre-fault window, from counting.

## Assumptions

- The trace context carries the call path and the parent span's start time;
  replies carry the server time.
- No message loss.
- The controller budgets bytes, not edge processing time: with live encoding
  at 20 B/s the last node's routine reply can miss the deadline by about 1 s
  ([experiments.md](experiments.md)).
