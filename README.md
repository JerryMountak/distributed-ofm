# Distributed OFM

An edge-cloud framework for observability: microservices run on edge nodes,
the root-cause analysis model runs in the cloud, and all evidence crosses one
shared, possibly slow uplink. The question it answers is how to keep fault
diagnosis timely when that uplink is small.

## How it works

Three mechanisms, each with its own trigger:

- **Local check (edge, every De = 15 s).** A small detector scores the raw
  metric window of every local service. When an alarm rises, the node sends a
  notice (service, score, window end) and nothing else. Healthy nodes send
  nothing.
- **Routine round (cloud, every Tr = 60 s).** The cloud names a window and
  gives each node a byte allowance and a deadline. Each node encodes metrics,
  logs and traces of all its services as compact items and sends them; the
  cloud then diagnoses with all modalities. This finds faults the detector
  cannot see.
- **Escalation (on an alarm or a suspicious round).** The cloud requests fresh
  items of the suspected services and their dependency neighbours, diagnoses
  each request once, widens the request when the ranking changes, and stops
  when the diagnosis is stable or quiet.

An item is a short prefix of a learned embedding (8 to 256 values) quantized
to 2, 4, 8 or 32 bits. A per-node controller picks the level so a reply fits
its allowance. Alarm notices go first on the uplink, then escalation
replies, then routine data. The cloud model detects anomalies, classifies
the fault and ranks services by root-cause score; items it did not get fresh
are reused with their age.

[docs/architecture.md](docs/architecture.md) describes every rule in detail.

## Repository

```text
src/distributed_ofm/
├── config.py            run configuration (W, De, Tr, budget, queue order, switches)
├── protocol/            messages and their exact wire size
├── runtime/             relay (shared uplink), cloud and edge processes; run summary
├── edge/
│   ├── detector.py      local detector and alarm layer
│   ├── detector_training/  detector training data, diagnostics, alarm selection
│   ├── round_controller.py  length/bits per item within a byte allowance
│   ├── features.py, live_items.py  log/trace items from raw telemetry
│   ├── telemetry.py     telemetry windows and the window buffer
│   ├── encoders/, projection/, quantization/  Mantis, MiniLM, nested projector, wire codec
│   └── data/            EADRO loading and trace statistics
├── cloud/
│   ├── evidence_store.py  latest item per (service, modality), with ages
│   ├── escalation/      escalation rules and the service dependency graph
│   ├── fusion/, heads/  per-service fusion and the diagnosis head
├── training/            the edge/cloud model (dofm_model.py) and the original OFM model
└── data/                EADRO windows and feature caches
scripts/                 data, training, selection, experiments, analysis, figures
configs/                 base run settings, experiment arms, training, data
deploy/                  container image for the edge host
results/                 trained models, validation outputs, experiment reports, figures
runs/                    run logs the Exp 1 figure and Exp 4 table read (all runs: release archive)
tests/
```

## Setup

```bash
uv sync                 # or: pip install -e .
python -m pytest
```

Python 3.14. The Mantis-8M and all-MiniLM-L6-v2 weights are downloaded from
Hugging Face on first use.

Data: the EADRO dataset (TrainTicket and SocialNetwork episodes with fault
injections; Lee et al., "Eadro: An End-to-End Troubleshooting Framework for
Microservices on Multi-source Data", ICSE 2023), from
<https://doi.org/10.5281/zenodo.7615393>. Unpack it so that
`data/datasets/eadro/TT Dataset/` and `data/datasets/eadro/SN Dataset/`
exist. Derived caches go in `data/features/`; neither is tracked.

## Reproducing

Each step writes what the next one reads. Trained models, selected settings,
experiment reports and the run logs the figures read are tracked in
`results/` and `runs/`, so step 5 works on a fresh clone; steps 1-4 are only
needed to rebuild them. Every experiment run (logs, configs, summaries) is in
the release archive `runs.tar.gz`; unpack it in the repository root.

1. **Feature caches.** The train/validation/test split, with the stride-60
   features of the original OFM model it was trained on, ships as
   `results/eadro/matryoshka/seed42.pt`. The caches built from it and the
   15 s stride caches used here:
   ```bash
   python -m distributed_ofm.data.trimodal_cache          # stride-60 reference cache
   for s in build_metric_windows build_detector_windows encode_metric_windows \
            build_observability_windows build_stride_trimodal; do
     python -m scripts.$s --config configs/eadro_stride15.json
   done
   python -m scripts.build_dofm_features                  # log/trace deviation items
   ```
2. **Models.**
   ```bash
   python -m scripts.train_dofm --config configs/train_dofm.json   # edge projector + cloud model
   python -m scripts.train_detector                                # edge detector
   ```
3. **Settings, on validation only.**
   ```bash
   python -m scripts.data_checks                                   # fault cases, round sizes
   python -m scripts.select_uncertain --config configs/train_dofm.json
   python -m scripts.select_level                                  # level cap, fixed levels
   ```
4. **Experiments** on the two-machine deployment
   ([docs/deployment.md](docs/deployment.md), [docs/experiments.md](docs/experiments.md)):
   ```bash
   python -m scripts.run_experiment run exp2_capacity --split validation
   python -m scripts.run_experiment report exp2_capacity --split validation
   ```
5. **Figures and tables.**
   ```bash
   python -m scripts.plot_results
   python -m scripts.plot_incident runs/arms/incident/test/e8_i3_o0 --out results/figures/exp1_incident.pdf --short-labels
   ```

## Documentation

- [docs/architecture.md](docs/architecture.md): mechanisms, messages, controller, escalation and evaluation rules
- [docs/models.md](docs/models.md): edge items, the edge/cloud model, training and validation
- [docs/edge_detector.md](docs/edge_detector.md): the local detector and the network-fault study
- [docs/deployment.md](docs/deployment.md): processes, machines, shaped uplink, checks
- [docs/experiments.md](docs/experiments.md): protocol, settings, how to run, run record
