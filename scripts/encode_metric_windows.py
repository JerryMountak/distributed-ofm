"""Encode raw metric windows with the locally cached Mantis backbone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from mantis.architecture import Mantis8M

from distributed_ofm.data.trimodal_cache import sha256_file
from distributed_ofm.edge.encoders.prompted_mantis import HierarchicalPromptModule, PromptedMantis


def build_model(config: dict):
    snapshot = Path(snapshot_download(config["metric_model"], local_files_only=True))
    net = Mantis8M(device=config["device"]).from_pretrained(str(snapshot)).to(config["device"])
    prompts = HierarchicalPromptModule(dim=net.hidden_dim, k_s=0, k_g=0, dropout=0)
    model = PromptedMantis(
        net, prompts, chunk_size=config["metric_chunk_size"],
        use_prompts=False, use_checkpoint=False,
    ).to(config["device"]).eval()
    return model, snapshot


def encode_batch(model, windows, zero_embedding):
    batch, services, metrics, samples = windows.shape
    flattened = windows.reshape(-1, samples)
    nonzero = flattened.ne(0).any(dim=1)
    encoded = zero_embedding.expand(len(flattened), -1).clone()
    if bool(nonzero.any()):
        encoded[nonzero] = model(flattened[nonzero, None, None, :])[:, 0, 0]
    return encoded.reshape(batch, services, metrics, -1).mean(dim=2)


def validate_reference(raw, encoded, reference, old_features):
    for episode in range(len(raw["episode_names"])):
        rows = torch.nonzero(raw["sample_idx"] == episode, as_tuple=True)[0]
        old_rows = torch.nonzero(reference["sample_idx"] == episode, as_tuple=True)[0]
        positions = torch.searchsorted(
            raw["window_bounds"][rows, 0].contiguous(),
            reference["window_bounds"][old_rows, 0].contiguous(),
        )
        if bool((positions >= len(rows)).any()):
            raise ValueError(f"reference embeddings missing for episode {episode}")
        if not torch.equal(raw["window_bounds"][rows[positions]], reference["window_bounds"][old_rows]):
            raise ValueError(f"reference embedding bounds differ for episode {episode}")
        expected = old_features["features"][old_rows].mean(dim=2)
        if not torch.allclose(encoded[rows[positions]], expected, atol=1e-5, rtol=1e-5):
            error = (encoded[rows[positions]] - expected).abs().max().item()
            raise ValueError(f"metric embeddings differ for episode {episode}: {error}")


def encode(config: dict):
    output = Path(config["metric_output"])
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {temporary}")
    raw_path = Path(config["raw_output"])
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    torch.set_num_threads(config["cpu_threads"])
    model, snapshot = build_model(config)
    device = config["device"]
    features = []
    with torch.inference_mode():
        zero = model(torch.zeros((1, 1, 1, raw["x"].shape[-1]), device=device))[0, 0, 0]
        for start in range(0, len(raw["x"]), config["metric_batch_size"]):
            batch = raw["x"][start:start + config["metric_batch_size"]].to(device)
            features.append(encode_batch(model, batch, zero).cpu())
            if start % (100 * config["metric_batch_size"]) == 0:
                print(f"encoded {start + len(batch)}/{len(raw['x'])} windows", flush=True)
    encoded = torch.cat(features)
    reference = torch.load(config["reference_cache"], map_location="cpu", weights_only=False)
    old_features = torch.load(config["reference_metric"], map_location="cpu", weights_only=False)
    validate_reference(raw, encoded, reference, old_features)
    torch.save({
        "metric": encoded, "raw_sha256": sha256_file(raw_path),
        "model": config["metric_model"], "model_sha256": sha256_file(snapshot / "model.safetensors"),
    }, temporary)
    temporary.replace(output)
    print(f"saved {output}: {len(encoded)} windows", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    encode(json.loads(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
