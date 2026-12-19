import numpy as np
import pytest

from app import codec


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_round_trip(bits):
    rng = np.random.default_rng(0)
    levels = 2 ** bits - 1
    z = rng.integers(0, levels + 1, size=(8, 6, 6)) / levels
    message = codec.pack(z, split=3, bits=bits)
    out, split, b = codec.unpack(message)
    assert (split, b) == (3, bits)
    np.testing.assert_allclose(out, z, atol=1e-6)


@pytest.mark.parametrize("shape,bits,expected", [((8, 6, 6), 2, 72), ((8, 12, 12), 4, 576), ((2, 6, 6), 1, 9),
                                                 ((8, 24, 24), 8, 4608)])
def test_payload_matches_notebook(shape, bits, expected):
    message = codec.pack(np.zeros(shape), split=1, bits=bits)
    assert codec.payload_size(message) == expected
    assert len(message) == codec.HEADER.size + expected


def test_rejects_bad_messages():
    message = codec.pack(np.zeros((2, 6, 6)), split=4, bits=1)
    with pytest.raises(ValueError):
        codec.unpack(message[:-1])
    with pytest.raises(ValueError):
        codec.unpack(b"XX" + message[2:])
    with pytest.raises(ValueError):
        codec.pack(np.zeros((2, 6, 6)), split=1, bits=3)
