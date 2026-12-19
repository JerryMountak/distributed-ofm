import numpy as np
import pytest

torch = pytest.importorskip("torch")

from distributed_ofm.edge.quantization import QuantSpec  # noqa: E402
from distributed_ofm.edge.quantization.fake_quant import (  # noqa: E402
    FakeQuantize,
    fake_quantize,
    quantization_spec_for_forward,
)
from distributed_ofm.edge.quantization.spec import SUPPORTED_BITS  # noqa: E402
from distributed_ofm.edge.quantization.wire import UniformCodec  # noqa: E402

SPECS = [QuantSpec(b, s) for b in (2, 4, 8) for s in (False, True)]


@pytest.mark.parametrize("spec", SPECS)
def test_matches_real_codec(spec):
    x = np.random.default_rng(1).normal(size=(8, 3, 48)).astype(np.float32)
    codec = UniformCodec(spec)
    expected = codec.decode(codec.encode(x))
    got = fake_quantize(torch.from_numpy(x), spec).numpy()
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_straight_through_gradient_is_identity():
    x = torch.randn(4, 16, requires_grad=True)
    fake_quantize(x, QuantSpec(2)).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_module_default_override_and_identity():
    x = torch.randn(2, 8)
    assert torch.equal(FakeQuantize()(x), x)
    fq = FakeQuantize(QuantSpec(8))
    assert not torch.equal(fq(x), fq(x, QuantSpec(2)))


def test_training_samples_supported_bits_and_eval_uses_configured_bits():
    sampled = quantization_spec_for_forward(
        training=True,
        quantization_aware=True,
        quantization_bits=8,
    )
    assert sampled is not None
    assert sampled.bits in SUPPORTED_BITS
    assert quantization_spec_for_forward(
        training=False,
        quantization_aware=True,
        quantization_bits=4,
    ) == QuantSpec(4)
