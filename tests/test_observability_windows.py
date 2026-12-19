import torch

from distributed_ofm.data.observability_windows import encode_logs, log_inputs
from distributed_ofm.edge.data.schemas import LogStream
from scripts.build_stride_trimodal import make_payload


def test_log_inputs_respect_overlapping_window_bounds_and_services():
    logs = {
        "service": LogStream([(1.0, "first"), (3.0, "second"), (4.0, "third")], {}),
        "other": LogStream([(1.0, "excluded")], {}),
    }
    cells = log_inputs(logs, torch.tensor([[0.0, 4.0], [2.0, 6.0]]), {"service": 0}, 50)
    assert cells == [
        (0, 0, "[service] first [SEP] [service] second"),
        (1, 0, "[service] second [SEP] [service] third"),
    ]


def test_repeated_log_texts_are_encoded_once_and_assigned_to_each_cell():
    class Model:
        def get_embedding_dimension(self):
            return 2

    class Encoder:
        model = Model()

        def encode(self, texts):
            assert texts == ["same", "other"]
            return torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    cells = [(0, 0, "same"), (1, 0, "same"), (1, 1, "other")]
    output = encode_logs(cells, Encoder(), 2, 2)
    assert output.tolist() == [[[1.0, 2.0], [0.0, 0.0]], [[1.0, 2.0], [3.0, 4.0]]]


def test_trimodal_payload_keeps_injections_and_train_only_trace_vocabulary():
    raw = {
        "anomaly_type": torch.tensor([1, 0, 0]),
        "root_cause_service": torch.tensor([0, -1, -1]),
        "service_mask": torch.ones(3, 1, dtype=torch.bool),
        "sample_idx": torch.tensor([0, 1, 2]),
        "window_bounds": torch.tensor([[0, 60], [0, 60], [0, 60]], dtype=torch.float64),
        "episode_names": ["train", "validation", "test"],
        "service_vocab": {"service": 0},
        "fault_types": ["normal", "cpu_load"],
        "split_episodes": {"train": [0], "validation": [1], "test": [2]},
        "injections": [[{"id": "event", "service": "service", "type": "cpu_load",
                         "start": 10.0, "end": 50.0, "root_service": 0}], [], []],
    }
    stats = [{("service", "train-path"): [1, 1, 1]},
             {("service", "held-out-path"): [2, 1, 2]}, {}]
    payload = make_payload(
        {"max_trace_keys": 5, "max_log_messages": 50}, raw,
        {"metric": torch.ones(3, 1, 2)},
        {"logs": torch.ones(3, 1, 3), "trace_stats": stats, "log_model": "local"},
    )
    assert payload["trace_vocab"] == {"train-path": 0}
    assert payload["injections"] == raw["injections"]
    assert payload["fault_onset_tick"] == [0, None, None]
    assert payload["sparse_trace_stats"] == stats
