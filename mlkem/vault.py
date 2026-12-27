import hashlib
import hmac
import secrets
import struct
from pathlib import Path
from typing import Any

from .kem import ml_kem_decaps, ml_kem_encaps
from .params import MLKEMParams, PARAM_BY_ID, resolve_params

MAGIC = b"MLKMV1\x00\x00"
HEADER_STRUCT = struct.Struct(">8sBB16sHQ")
TAG_BYTES = 32
NONCE_BYTES = 16
BLOCK_BYTES = 4096


def _derive_keys(shared_secret: bytes, nonce: bytes, param_id: int) -> tuple[bytes, bytes]:
    pid = bytes([param_id])
    enc_key = hashlib.sha3_256(b"MLKMV1:enc:" + pid + nonce + shared_secret).digest()
    mac_key = hashlib.sha3_256(b"MLKMV1:mac:" + pid + nonce + shared_secret).digest()
    return enc_key, mac_key


def _xor_keystream(data: bytes, enc_key: bytes, nonce: bytes) -> bytes:
    out = bytearray(len(data))
    view = memoryview(data)
    prefix = b"MLKMV1:ks:" + enc_key + nonce
    offset = 0
    counter = 0
    while offset < len(data):
        chunk_len = min(BLOCK_BYTES, len(data) - offset)
        stream = hashlib.shake_256(prefix + counter.to_bytes(8, "big")).digest(chunk_len)
        for i in range(chunk_len):
            out[offset + i] = view[offset + i] ^ stream[i]
        offset += chunk_len
        counter += 1
    return bytes(out)


def _compute_tag(mac_key: bytes, authenticated_bytes: bytes) -> bytes:
    return hmac.new(mac_key, authenticated_bytes, hashlib.sha3_256).digest()


def seal_bytes(
    plaintext: bytes, ek: bytes, params: str | MLKEMParams = "ML-KEM-768"
) -> bytes:
    p = resolve_params(params)
    shared_secret, ct = ml_kem_encaps(ek, p)
    nonce = secrets.token_bytes(NONCE_BYTES)
    enc_key, mac_key = _derive_keys(shared_secret, nonce, p.param_id)
    header = HEADER_STRUCT.pack(MAGIC, p.param_id, 0, nonce, len(ct), len(plaintext))
    body = _xor_keystream(plaintext, enc_key, nonce)
    envelope = header + ct + body
    tag = _compute_tag(mac_key, envelope)
    return envelope + tag


def _parse_header(blob: bytes) -> tuple[MLKEMParams, bytes, int, int]:
    if len(blob) < HEADER_STRUCT.size + TAG_BYTES:
        raise ValueError("vault blob too short")
    magic, param_id, flags, nonce, ct_len, payload_len = HEADER_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("invalid vault header magic")
    if flags != 0:
        raise ValueError(f"unsupported vault flags: {flags}")
    if param_id not in PARAM_BY_ID:
        raise ValueError(f"unknown vault parameter id: {param_id}")
    params = PARAM_BY_ID[param_id]
    if ct_len != params.ct_bytes:
        raise ValueError(f"expected ciphertext length {params.ct_bytes}, got {ct_len}")
    expected_total = HEADER_STRUCT.size + ct_len + payload_len + TAG_BYTES
    if len(blob) != expected_total:
        raise ValueError(f"vault length mismatch: expected {expected_total}, got {len(blob)}")
    return params, nonce, ct_len, payload_len


def open_bytes(blob: bytes, dk: bytes) -> bytes:
    params, nonce, ct_len, _ = _parse_header(blob)
    ct_start = HEADER_STRUCT.size
    ct_end = ct_start + ct_len
    tag_start = len(blob) - TAG_BYTES
    ct = blob[ct_start:ct_end]
    body = blob[ct_end:tag_start]
    stored_tag = blob[tag_start:]
    shared_secret = ml_kem_decaps(dk, ct, params)
    enc_key, mac_key = _derive_keys(shared_secret, nonce, params.param_id)
    expected_tag = _compute_tag(mac_key, blob[:tag_start])
    if not hmac.compare_digest(expected_tag, stored_tag):
        raise ValueError("vault authentication failed")
    return _xor_keystream(body, enc_key, nonce)


def inspect_bytes(blob: bytes) -> dict[str, Any]:
    params, nonce, ct_len, payload_len = _parse_header(blob)
    return {
        "format": "MLKMV1",
        "algorithm": params.name,
        "header_bytes": HEADER_STRUCT.size,
        "ct_bytes": ct_len,
        "payload_bytes": payload_len,
        "tag_bytes": TAG_BYTES,
        "total_bytes": len(blob),
        "nonce_hex": nonce.hex(),
    }


def seal_file(
    in_path: str | Path,
    out_path: str | Path,
    ek: bytes,
    params: str | MLKEMParams = "ML-KEM-768",
) -> None:
    data = Path(in_path).read_bytes()
    sealed = seal_bytes(data, ek, params)
    Path(out_path).write_bytes(sealed)


def open_file(in_path: str | Path, out_path: str | Path, dk: bytes) -> None:
    blob = Path(in_path).read_bytes()
    plaintext = open_bytes(blob, dk)
    Path(out_path).write_bytes(plaintext)


def inspect_file(in_path: str | Path) -> dict[str, Any]:
    return inspect_bytes(Path(in_path).read_bytes())
