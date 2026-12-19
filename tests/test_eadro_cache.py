import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from distributed_ofm.data.eadro import load_experiment_data
from distributed_ofm.data.trimodal_cache import (
    dataset_sha256,
    feature_spec,
    fault_onset_metadata,
    load_trimodal_cache,
    sha256_file,
)
from distributed_ofm.edge.data.schemas import FaultEvent


class EADROCacheTests(unittest.TestCase):
    def test_load_experiment_data_derives_active_service_mask(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            feature_path = root / "features.pt"
            label_path = root / "labels.pt"
            features = torch.randn(3, 2, 2, 4)
            windows = torch.tensor(
                [
                    [[[1.0], [1.0]], [[0.0], [0.0]]],
                    [[[1.0], [1.0]], [[1.0], [0.0]]],
                    [[[0.0], [0.0]], [[1.0], [1.0]]],
                ]
            )
            labels = torch.tensor([0, 1, 0])
            roots = torch.tensor([-1, 0, -1])
            groups = torch.tensor([0, 0, 1])
            torch.save({"features": features}, feature_path)
            torch.save(
                {
                    "x": windows,
                    "anomaly_type": labels,
                    "root_cause_service": roots,
                    "sample_idx": groups,
                    "fault_types": ["normal", "fault"],
                },
                label_path,
            )

            data = load_experiment_data(feature_path, label_path)

            self.assertEqual(data["features"].shape, features.shape)
            self.assertEqual(data["anomaly_type"].tolist(), labels.tolist())
            self.assertEqual(
                data["service_mask"].tolist(),
                [[True, False], [True, True], [False, True]],
            )

    def test_trimodal_cache_checks_source_hash_and_returns_episode_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.bin"
            source_path.write_bytes(b"source")
            dataset = root / "dataset"
            dataset_data = dataset / "app" / "data"
            dataset_data.mkdir(parents=True)
            (dataset_data / "fault.json").write_text("fault", encoding="utf-8")
            cache_path = root / "trimodal.pt"
            payload = {
                "format_version": 1,
                "cache_name": "eadro_trimodal_seed42",
                "split_seed": 42,
                "embeddings": torch.randn(3, 2, 1, 3),
                "input_dims": {"metric": 1, "log": 1, "trace": 1},
                "sample_idx": torch.tensor([0, 1, 2]),
                "anomaly_type": torch.tensor([0, 1, 0]),
                "root_cause_service": torch.tensor([-1, 0, -1]),
                "service_mask": torch.ones(3, 2, dtype=torch.bool),
                "split_episodes": {
                    "train": [0],
                    "validation": [1],
                    "test": [2],
                },
                "source_cache_paths_and_sha256": {
                    str(source_path): sha256_file(source_path)
                },
                "trace_vocab": {"request": 0},
                "service_vocab": {"service": 0, "other": 1},
                "fault_types": ["normal", "fault"],
                "episode_names": ["SN train", "TT validation", "TT test"],
                "window_bounds": torch.tensor(
                    [[0.0, 60.0], [60.0, 120.0], [120.0, 180.0]],
                    dtype=torch.float64,
                ),
                "fault_onset_tick": [None, 0, 0],
                "fault_onset_timestamp": [None, 61.5, 120.5],
                "fault_onset_before_first_tick": [False, False, False],
                "fault_onset_flag": torch.tensor([False, True, True]),
                "max_trace_keys": 12,
                "max_log_messages": 50,
                "log_encoder": "test",
                "trace_stats": ("mean",),
            }
            payload["manifest"] = {
                "fault_onset_source": "test manifest",
                "checkpoint_path": str(source_path),
                "checkpoint_sha256": sha256_file(source_path),
                "dataset_path": str(dataset),
                "dataset_sha256": dataset_sha256(dataset),
                "window_size_seconds": 60,
                "window_stride_seconds": 60,
                "feature_spec": feature_spec(payload),
            }
            torch.save(payload, cache_path)

            data, input_dims, trace_vocab, _ = load_trimodal_cache(cache_path)

            self.assertEqual(data["sample_idx"].tolist(), [0, 1, 2])
            self.assertEqual(data["episode_names"], payload["episode_names"])
            self.assertEqual(data["window_bounds"].shape, (3, 2))
            self.assertEqual(data["fault_onset_tick"], [None, 0, 0])
            self.assertEqual(data["fault_onset_timestamp"], [None, 61.5, 120.5])
            self.assertEqual(data["fault_onset_flag"].tolist(), [False, True, True])
            self.assertEqual(data["manifest"]["fault_onset_source"], "test manifest")
            self.assertEqual(data["max_trace_keys"], 12)
            self.assertEqual(input_dims, payload["input_dims"])
            self.assertEqual(trace_vocab, payload["trace_vocab"])

            payload["manifest"]["window_stride_seconds"] = 15
            torch.save(payload, cache_path)
            self.assertEqual(load_trimodal_cache(cache_path)[0]["manifest"]["window_stride_seconds"], 15)
            overlapping = copy.deepcopy(payload)
            for key in ("embeddings", "sample_idx", "anomaly_type", "root_cause_service",
                        "service_mask", "fault_onset_flag"):
                overlapping[key] = torch.cat((overlapping[key], overlapping[key][:1]))
            overlapping["window_bounds"] = torch.cat((
                overlapping["window_bounds"], torch.tensor([[15.0, 75.0]], dtype=torch.float64)
            ))
            torch.save(overlapping, cache_path)
            load_trimodal_cache(cache_path)
            overlapping["window_bounds"][-1] = torch.tensor([10.0, 70.0])
            torch.save(overlapping, cache_path)
            with self.assertRaisesRegex(ValueError, "invalid window stride"):
                load_trimodal_cache(cache_path)
            payload["manifest"]["window_stride_seconds"] = 0
            torch.save(payload, cache_path)
            with self.assertRaisesRegex(ValueError, "invalid window parameters"):
                load_trimodal_cache(cache_path)
            payload["manifest"]["window_stride_seconds"] = 60

            payload["fault_onset_flag"][1] = False
            torch.save(payload, cache_path)
            with self.assertRaisesRegex(ValueError, "inconsistent onset flags"):
                load_trimodal_cache(cache_path)
            payload["fault_onset_flag"][1] = True
            payload["fault_onset_tick"][2] = 1
            torch.save(payload, cache_path)
            with self.assertRaisesRegex(ValueError, "invalid onset tick"):
                load_trimodal_cache(cache_path)
            payload["fault_onset_tick"][2] = 0
            payload["manifest"]["checkpoint_sha256"] = "bad"
            torch.save(payload, cache_path)
            with self.assertRaisesRegex(ValueError, "checkpoint hash"):
                load_trimodal_cache(cache_path)
            payload["manifest"]["checkpoint_sha256"] = sha256_file(source_path)
            payload["manifest"]["feature_spec"]["max_trace_keys"] = 13
            torch.save(payload, cache_path)
            with self.assertRaisesRegex(ValueError, "feature specification"):
                load_trimodal_cache(cache_path)
            payload["manifest"]["feature_spec"] = feature_spec(payload)
            torch.save(payload, cache_path)
            (dataset_data / "fault.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset hash"):
                load_trimodal_cache(cache_path)
            (dataset_data / "fault.json").write_text("fault", encoding="utf-8")
            source_path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source has changed"):
                load_trimodal_cache(cache_path)

    def test_fault_onset_metadata_uses_first_overlapping_window(self):
        samples = [
            SimpleNamespace(
                faults=[
                    FaultEvent(
                        fault_id="f0",
                        service="service",
                        fault_type="cpu_load",
                        start_ts=65.0,
                        end_ts=95.0,
                    )
                ]
            ),
            SimpleNamespace(faults=[]),
        ]

        ticks, timestamps, before_first, flags = fault_onset_metadata(
            samples,
            [(0, 0.0, 60.0), (0, 60.0, 120.0), (1, 0.0, 60.0)],
        )

        self.assertEqual(ticks, [1, None])
        self.assertEqual(timestamps, [65.0, None])
        self.assertEqual(before_first, [False, False])
        self.assertEqual(flags.tolist(), [False, True, False])


if __name__ == "__main__":
    unittest.main()
