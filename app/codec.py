"""Wire format between the camera and the edge server.

The camera's bottleneck produces values in [0, 1] that are already quantized to
`bits` bits (levels 0 .. 2**bits - 1). They are packed densely into bytes, so the
message size is exactly channels * height * width * bits / 8 bytes, the payload
size used in the notebook.

Message layout (all integers little-endian):
    magic   2 bytes   b"NP"
    version 1 byte    1
    split   1 byte    stage after which the network was cut (1-4)
    bits    1 byte    bits per value (1, 2, 4 or 8)
    c, h, w 3 x uint16
    data    ceil(c*h*w*bits/8) bytes, values packed MSB first
The 11-byte header identifies the configuration; it is reported separately from
the feature payload.
"""
import struct

import numpy as np

MAGIC = b"NP"
VERSION = 1
HEADER = struct.Struct("<2sBBBHHH")


def quantized_to_levels(z, bits):
    """Map quantized floats in [0, 1] to integer levels 0 .. 2**bits - 1."""
    levels = 2 ** bits - 1
    return np.clip(np.rint(np.asarray(z, dtype=np.float32) * levels), 0, levels).astype(np.uint8)


def levels_to_quantized(q, bits):
    return q.astype(np.float32) / (2 ** bits - 1)


def pack(z, split, bits):
    """Pack a (C, H, W) array of quantized values into a message."""
    if bits not in (1, 2, 4, 8):
        raise ValueError("bits must be 1, 2, 4 or 8")
    z = np.asarray(z)
    if z.ndim != 3:
        raise ValueError("expected a (C, H, W) array")
    c, h, w = z.shape
    q = quantized_to_levels(z, bits).reshape(-1)
    # Expand every value into `bits` binary digits (MSB first), then pack 8 digits per byte.
    digits = ((q[:, None] >> np.arange(bits - 1, -1, -1, dtype=np.uint8)) & 1).astype(np.uint8)
    data = np.packbits(digits.reshape(-1)).tobytes()
    return HEADER.pack(MAGIC, VERSION, split, bits, c, h, w) + data


def unpack(message):
    """Inverse of pack(): returns (z, split, bits) with z of shape (C, H, W)."""
    if len(message) < HEADER.size:
        raise ValueError("message too short")
    magic, version, split, bits, c, h, w = HEADER.unpack_from(message)
    if magic != MAGIC or version != VERSION:
        raise ValueError("not a NeoPixel message")
    if bits not in (1, 2, 4, 8):
        raise ValueError("bad bit width")
    n = c * h * w
    expected = HEADER.size + (n * bits + 7) // 8
    if len(message) != expected:
        raise ValueError(f"expected {expected} bytes, got {len(message)}")
    digits = np.unpackbits(np.frombuffer(message, dtype=np.uint8, offset=HEADER.size))[: n * bits]
    weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint16)
    q = (digits.reshape(n, bits).astype(np.uint16) * weights).sum(1).astype(np.uint8)
    return levels_to_quantized(q, bits).reshape(c, h, w), split, bits


def payload_size(message):
    """Bytes of feature data in a message, without the header."""
    return len(message) - HEADER.size
