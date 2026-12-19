import unittest

import torch

from distributed_ofm.training.trimodal_prefix import (
    TrimodalPrefixModel,
    truncate_and_pad,
)


class TruncateAndPadTests(unittest.TestCase):
    def test_preserves_prefix_and_shape_and_zeros_suffix(self):
        z = torch.randn(2, 5, 7, 16)

        result = truncate_and_pad(z, 8)
        expected = z.clone()
        expected[..., 8:] = 0

        self.assertEqual(result.shape, z.shape)
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.equal(result[..., :8], z[..., :8]))
        self.assertTrue(torch.count_nonzero(result[..., 8:]) == 0)

    def test_full_width_is_unchanged(self):
        z = torch.randn(2, 5, 7, 16)

        self.assertTrue(torch.equal(truncate_and_pad(z, 16), z))

    def test_rejects_invalid_prefix_width(self):
        z = torch.randn(2, 5, 7, 16)

        for k in (0, 17):
            with self.subTest(k=k), self.assertRaises(ValueError):
                truncate_and_pad(z, k)


class TrimodalPrefixModelTests(unittest.TestCase):
    def test_shared_projector_preserves_service_axis_and_full_width_path(self):
        torch.manual_seed(7)
        model = TrimodalPrefixModel(
            input_dims={"metric": 4, "log": 6, "trace": 3},
            n_classes=3,
            prefix_dims=(8, 256),
            normal_idx=0,
            dropout=0.0,
            truncated_prefix_weight=2.0,
            lambda_cls=1.0,
            lambda_rca=1.0,
            lambda_det=0.3,
        ).eval()
        batch, services = 2, 5
        metric = torch.randn(batch, services, 4)
        log = torch.randn(batch, services, 6)
        trace = torch.randn(batch, services, 3)
        embeddings = torch.cat((metric, log, trace), dim=-1).unsqueeze(-2)
        service_mask = torch.tensor([[True, True, False, True, True], [True] * services])

        with torch.inference_mode():
            projected, _ = model._project_modalities(embeddings, service_mask)
            outputs = model(embeddings, service_mask)

        self.assertEqual(projected.shape, (batch, services, 3, 256))
        self.assertEqual(set(outputs), {8, 256})
        self.assertEqual(outputs[8]["service_logits"].shape, (batch, services))


if __name__ == "__main__":
    unittest.main()
