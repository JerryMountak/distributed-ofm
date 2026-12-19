import numpy as np
import pytest

from distributed_ofm.edge.quantization import QuantSpec
from distributed_ofm.edge.quantization.wire import QuantizedBlock, UniformCodec

SPECS = [QuantSpec(b, s) for b in (2, 4, 8) for s in (False, True)]


def _x(shape=(4, 3, 64), seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


@pytest.mark.parametrize("spec", SPECS)
def test_roundtrip_error_bounded_by_half_step(spec):
    x = _x()
    codec = UniformCodec(spec)
    block = codec.encode(x)
    err = np.abs(codec.decode(block) - x)
    step = block.scale.astype(np.float32)[..., None]
    # half a step, plus slack for float16 rounding of scale/zero-point
    assert (err <= 0.5 * step + 2e-3 * np.abs(x).max()).all()


def test_error_decreases_with_bits():
    x = _x()
    mse = [np.mean((UniformCodec(QuantSpec(b)).decode(UniformCodec(QuantSpec(b)).encode(x)) - x) ** 2) for b in (2, 4, 8)]
    assert mse[0] > mse[1] > mse[2]


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize("dim", [1, 5, 32, 100])
def test_wire_size_is_honest(spec, dim):
    x = _x((6, dim))
    block = UniformCodec(spec).encode(x)
    wire = block.to_bytes()
    assert len(wire) == block.nbytes == 6 * spec.wire_bytes(dim)


@pytest.mark.parametrize("spec", SPECS)
def test_serialization_roundtrip_is_exact(spec):
    codec = UniformCodec(spec)
    x = _x((4, 3, 40))
    block = codec.encode(x)
    back = QuantizedBlock.from_bytes(block.to_bytes(), spec, 40, (4, 3))
    np.testing.assert_array_equal(codec.decode(back), codec.decode(block))


def test_single_vector_no_batch_dims():
    spec = QuantSpec(4)
    codec = UniformCodec(spec)
    x = _x((16,))
    block = codec.encode(x)
    back = QuantizedBlock.from_bytes(block.to_bytes(), spec, 16)
    np.testing.assert_array_equal(codec.decode(back), codec.decode(block))


@pytest.mark.parametrize("spec", SPECS)
def test_constant_and_zero_vectors_do_not_blow_up(spec):
    x = np.stack([np.zeros(32), np.full(32, 0.7)]).astype(np.float32)
    out = UniformCodec(spec).decode(UniformCodec(spec).encode(x))
    assert np.isfinite(out).all()
    assert np.abs(out - x).max() < 1e-2


def test_prefix_scale_is_computed_on_the_prefix_only():
    # an outlier outside the sent prefix must not inflate the scale
    x = np.ones((1, 64), dtype=np.float32) * 0.1
    x[0, 60] = 100.0
    codec = UniformCodec(QuantSpec(4))
    assert codec.encode(x[:, :16]).scale[0] < 1e-3
    assert codec.encode(x).scale[0] > 1.0


def test_decode_rejects_spec_mismatch():
    block = UniformCodec(QuantSpec(4)).encode(_x((2, 8)))
    with pytest.raises(ValueError):
        UniformCodec(QuantSpec(8)).decode(block)


def test_invalid_bits_rejected():
    with pytest.raises(ValueError):
        QuantSpec(3)
