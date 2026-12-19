import numpy as np
import pytest

from distributed_ofm.edge.quantization.wire import packing


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dim", [1, 3, 7, 16, 33, 128])
def test_pack_roundtrip_and_size(bits, dim):
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 1 << bits, size=(5, 2, dim), dtype=np.uint8)
    packed = packing.pack(codes, bits)
    assert packed.shape[-1] == -(-dim * bits // 8)
    np.testing.assert_array_equal(packing.unpack(packed, bits, dim), codes)


def test_unpack_rejects_wrong_length():
    with pytest.raises(ValueError):
        packing.unpack(np.zeros((2, 3), dtype=np.uint8), 4, 16)
