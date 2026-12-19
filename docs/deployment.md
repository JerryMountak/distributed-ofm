# Deployment

Every run uses separate relay, cloud and edge processes
(`distributed_ofm.runtime.main`) on two machines.

## Processes and machines

- **Cloud**: this host, a plain process. Laptop, Intel Core Ultra 7 258V,
  8 CPUs, Fedora, Wi-Fi.
- **Edge site**: the relay and three edge nodes in Docker on the edge host
  `toshinori` (Intel Core i7-8559U, 8 CPUs, 31 GB, Ubuntu 24.04). Relay and
  OS on CPUs 0-1; each edge pinned to 2 of CPUs 2-7. The host also runs k3s
  and RabbitMQ, left on; each run records the load average and hardware of
  both hosts in `deploy.json`.
- **Uplink**: edges reach the relay over a local Docker network. The relay
  shapes all edge-to-cloud traffic to the configured capacity profile and
  sends it over the real network to the cloud through an ssh tunnel opened
  from the cloud host (the cloud host is behind NAT). Caller views between
  edge nodes go through the relay unshaped and are not uplink bytes.
- **Clock**: all processes get the same start time and log experiment-clock
  milliseconds. The cloud's start is shifted by the measured offset between
  the hosts (shortest-round-trip probe over ssh before and after each run;
  both hosts use NTP). Measured offset -1.7 to -2.5 ms, round trip about 2 ms.
- **Bytes**: protocol message bytes, the same at edge, relay and cloud; the
  4-byte frame length and TCP/IP headers are excluded. No message loss is
  modelled (TCP).
- **Image**: `deploy/Containerfile`, built on the edge host once per commit
  as `dofm:<commit>` (`-dirty` when `src` has local changes). It carries Mantis
  and MiniLM at the revisions pinned in `runtime/models.py`.

## Running

One run (prepare here, sync to `~/dofm/runs/` on the edge host, start relay
and edges, run the cloud, copy the logs back):

```bash
python -m scripts.run_deployment --episode 11 --run-dir runs/ep11 --mode remote [--duration-s 200]
python -m scripts.run_deployment --episode 11 --injection 1 --offset-step 0 --run-dir runs/case --mode remote
python -m distributed_ofm.runtime.summary runs/case [runs/other]   # summary; with two runs, compare decisions
```

`--mode local` runs every process on this host (development). A fresh run
directory is a reset. Every process reads only its run directory (episode
windows per node, detector, model, threshold) and logs to
`<run dir>/logs/<process>.jsonl`.

A **case run** covers one fault injection (`case_segment` in
`runtime/main.py`): it starts at the first window after the previous fault
ended and ends 300 s after t_f. Rounds are phased so t_f falls at one of 4
offsets after a round, Tr/4 apart in whole 15 s steps (Tr = 30 s: 2
offsets; Tr = 15 s: 1), so results do not depend on where the fault lands
between rounds. The previous fault counts as already
diagnosed, and each edge gets the statistics history of the windows before
the run start, as in a system that ran through them. If the round before t_f
falls before the run's first round, the cloud receives that round's replies
at the time the shared link would have delivered them (`runtime/seed.py`), so
it has the items a running system would reuse.

Several case runs (`scripts/run_cases.py`, used by `run_experiment`) run in
parallel, each with its own relay port; replayed-item runs use little edge
CPU. Live-item runs, which measure edge time, run one at a time.

## Live items

With `"live_items": true` each edge computes its items from raw telemetry
instead of replaying cached ones (`edge/live_items.py`). At every window end
a node computes log statistics (MiniLM once per new template) and its own
span statistics, and sends caller views to the nodes hosting the called
services. A request waits until the window has every node's view (at most
5 s), then Mantis and the z-scores run before the projector.
`scripts/check_live_items.py` replays each validation episode through three
in-process nodes: all items equal the cached ones (metrics within 3e-6, logs
within 7e-7, traces exact).

Live vs cached items on one case (same image and hosts): the same 13
diagnoses and decisions; replies up to 1.4 s later, correct diagnosis 18.0 s
vs 17.4 s after t_f. Most live edge time is MiniLM on new templates and
Mantis (about 0.5 s per node per round).

## Deployment checks

`configs/deploy_check.json`: 20 kB/s with a drop to 10 kB/s at 120-150 s,
validation episode 11, two runs.

- Throughput follows the profile: at most 20.0 kB/s outside the drop and
  10.0 kB/s inside; each round's 83,484 bytes arrived in 4.22 s (8.40 s in
  the drop), 98-99% of what the profile allows.
- Byte counts agree at edge, relay and cloud; no late reply, no reply over
  its share.
- Repeatability: both runs made the same decisions (events, items, levels,
  windows). Tolerance on two machines: 250 ms for cloud requests and edge
  sends; arrival order within a round may differ by up to the transmission
  time of the other replies. The real network between the sites adds
  2-50 ms relay-to-cloud transit for most frames, up to 126 ms.
- Running 8 case runs at once gave the same diagnoses at every round and
  the same bytes as running them alone; delays within 0.03 s.

Every run's summary repeats the byte check, and `analyze_runs` checks that
bytes and encoder runs recomputed from the reply logs equal each edge's own
counters.

## After a hard stop

Runs use relay ports 7710-7717; the runner clears stale ssh tunnels on them
when it starts. After a hard stop (not Ctrl-C) also remove the containers:

```bash
ssh toshinori 'docker ps -aq --filter name=^dofm- | xargs -r docker rm -f'
```
