from .params import N, Q


def compress(x: int, d: int) -> int:
    if not (1 <= d <= 12):
        raise ValueError(f"d must be in 1..12, got {d}")
    # q=3329 is odd, so round-half-up matches integer floor((x*2^d + q//2) / q)
    return (((x % Q) << d) + (Q >> 1)) // Q & ((1 << d) - 1)


def decompress(y: int, d: int) -> int:
    if not (1 <= d <= 12):
        raise ValueError(f"d must be in 1..12, got {d}")
    # Exact FIPS 203 round-half-up; Python's round() uses ties-to-even
    mask = (1 << d) - 1
    return (Q * (y & mask) + (1 << (d - 1))) >> d


def compress_poly(poly: list[int], d: int) -> list[int]:
    return [compress(c, d) for c in poly]


def decompress_poly(poly: list[int], d: int) -> list[int]:
    return [decompress(c, d) for c in poly]


def byte_encode(coeffs: list[int], d: int) -> bytes:
    if not (1 <= d <= 12):
        raise ValueError(f"d must be in 1..12, got {d}")
    if len(coeffs) != N:
        raise ValueError(f"expected {N} coefficients, got {len(coeffs)}")
    modulus = Q if d == 12 else (1 << d)
    mask = (1 << d) - 1
    acc = 0
    bit_pos = 0
    out = bytearray(32 * d)
    out_idx = 0
    for c in coeffs:
        if not (0 <= c < modulus):
            raise ValueError(f"coefficient {c} out of range [0, {modulus - 1}]")
        acc |= (c & mask) << bit_pos
        bit_pos += d
        while bit_pos >= 8:
            out[out_idx] = acc & 0xFF
            out_idx += 1
            acc >>= 8
            bit_pos -= 8
    return bytes(out)


def byte_decode(data: bytes | bytearray, d: int) -> list[int]:
    if not (1 <= d <= 12):
        raise ValueError(f"d must be in 1..12, got {d}")
    expected_len = 32 * d
    if len(data) != expected_len:
        raise ValueError(f"expected {expected_len} bytes for d={d}, got {len(data)}")
    mask = (1 << d) - 1
    coeffs = [0] * N
    acc = 0
    bits_in_acc = 0
    byte_idx = 0
    for i in range(N):
        while bits_in_acc < d:
            acc |= data[byte_idx] << bits_in_acc
            byte_idx += 1
            bits_in_acc += 8
        val = acc & mask
        acc >>= d
        bits_in_acc -= d
        coeffs[i] = val % Q if d == 12 else val
    return coeffs


def check_modulus_encoding(data: bytes, k: int) -> bool:
    for i in range(k):
        block = data[384 * i : 384 * (i + 1)]
        if byte_encode(byte_decode(block, 12), 12) != block:
            return False
    return True
