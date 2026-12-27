import hashlib

from .params import N, Q


def h_hash(data: bytes) -> bytes:
    return hashlib.sha3_256(data).digest()


def g_hash(data: bytes) -> tuple[bytes, bytes]:
    digest = hashlib.sha3_512(data).digest()
    return digest[:32], digest[32:]


def j_hash(data: bytes) -> bytes:
    return hashlib.shake_256(data).digest(32)


def prf(eta: int, seed: bytes, counter: int) -> bytes:
    if len(seed) != 32:
        raise ValueError(f"PRF seed must be 32 bytes, got {len(seed)}")
    if not (0 <= counter <= 255):
        raise ValueError(f"PRF counter must be in 0..255, got {counter}")
    return hashlib.shake_256(seed + bytes([counter])).digest(64 * eta)


def sample_ntt(seed_bytes: bytes) -> list[int]:
    if len(seed_bytes) != 34:
        raise ValueError(f"sample_ntt seed must be 34 bytes, got {len(seed_bytes)}")
    xof = hashlib.shake_128(seed_bytes)
    squeeze_len = 840
    buf = xof.digest(squeeze_len)
    pos = 0
    coeffs: list[int] = []
    while len(coeffs) < N:
        if pos + 3 > len(buf):
            squeeze_len += 168
            buf = xof.digest(squeeze_len)
        b0 = buf[pos]
        b1 = buf[pos + 1]
        b2 = buf[pos + 2]
        pos += 3
        d1 = b0 + 256 * (b1 & 0x0F)
        d2 = (b1 >> 4) + 16 * b2
        if d1 < Q:
            coeffs.append(d1)
        if d2 < Q and len(coeffs) < N:
            coeffs.append(d2)
    return coeffs


def sample_poly_cbd(buf: bytes, eta: int) -> list[int]:
    expected = 64 * eta
    if len(buf) != expected:
        raise ValueError(f"expected {expected} bytes for eta={eta}, got {len(buf)}")
    bits = int.from_bytes(buf, "little")
    mask = (1 << eta) - 1
    shift = 2 * eta
    coeffs = [0] * N
    for i in range(N):
        x = (bits & mask).bit_count()
        y = ((bits >> eta) & mask).bit_count()
        coeffs[i] = (x - y) % Q
        bits >>= shift
    return coeffs
