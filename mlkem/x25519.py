import hmac

P = (1 << 255) - 19
A24 = 121665
KEY_BYTES = 32
BASE_POINT = (9).to_bytes(KEY_BYTES, "little")
_ZERO_POINT = bytes(KEY_BYTES)


def clamp_scalar(k: bytes) -> bytes:
    if len(k) != KEY_BYTES:
        raise ValueError(f"X25519 scalar must be {KEY_BYTES} bytes, got {len(k)}")
    buf = bytearray(k)
    buf[0] &= 248
    buf[31] &= 127
    buf[31] |= 64
    return bytes(buf)


def _decode_u(u: bytes) -> int:
    if len(u) != KEY_BYTES:
        raise ValueError(f"X25519 coordinate must be {KEY_BYTES} bytes, got {len(u)}")
    buf = bytearray(u)
    buf[31] &= 127
    return int.from_bytes(buf, "little") % P


def _cswap(swap: int, x2: int, x3: int) -> tuple[int, int]:
    mask = -swap
    dummy = mask & (x2 ^ x3)
    return x2 ^ dummy, x3 ^ dummy


def _montgomery_ladder(k: int, u: int) -> int:
    x1 = u
    x2 = 1
    z2 = 0
    x3 = u
    z3 = 1
    swap = 0
    for t in range(254, -1, -1):
        kt = (k >> t) & 1
        swap ^= kt
        x2, x3 = _cswap(swap, x2, x3)
        z2, z3 = _cswap(swap, z2, z3)
        swap = kt

        a = (x2 + z2) % P
        aa = (a * a) % P
        b = (x2 - z2) % P
        bb = (b * b) % P
        e = (aa - bb) % P
        c = (x3 + z3) % P
        d = (x3 - z3) % P
        da = (d * a) % P
        cb = (c * b) % P
        s = (da + cb) % P
        x3 = (s * s) % P
        diff = (da - cb) % P
        z3 = (x1 * ((diff * diff) % P)) % P
        x2 = (aa * bb) % P
        z2 = (e * (aa + A24 * e)) % P

    x2, x3 = _cswap(swap, x2, x3)
    z2, z3 = _cswap(swap, z2, z3)
    # pow(0, P - 2, P) returns 0, mapping the point at infinity to 0 as RFC 7748 requires
    return (x2 * pow(z2, P - 2, P)) % P


def x25519(scalar: bytes, u_coord: bytes) -> bytes:
    k = int.from_bytes(clamp_scalar(scalar), "little")
    u = _decode_u(u_coord)
    return _montgomery_ladder(k, u).to_bytes(KEY_BYTES, "little")


def x25519_base(scalar: bytes) -> bytes:
    return x25519(scalar, BASE_POINT)


def x25519_shared(sk: bytes, pk: bytes) -> bytes:
    ss = x25519(sk, pk)
    if hmac.compare_digest(ss, _ZERO_POINT):
        raise ValueError("X25519 shared secret is all zeros (low-order point)")
    return ss
