import hashlib
import hmac
import io
import secrets
import struct
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from .kem import (
    ml_kem_decaps,
    ml_kem_encaps,
    validate_decapsulation_key,
    validate_encapsulation_key,
)
from .params import (
    MLKEMParams,
    ML_KEM_768,
    PARAM_BY_DK_SIZE,
    PARAM_BY_EK_SIZE,
    PARAM_BY_ID,
    resolve_params,
)
from .xwing import (
    XWING_CT_BYTES,
    XWING_NAME,
    XWING_PARAM_ID,
    XWING_PK_BYTES,
    XWING_SK_BYTES,
    XWING_SK_SEED_BYTES,
    xwing_decaps,
    xwing_encaps,
    xwing_keygen_derand,
)

MAGIC_V1 = b"MLKMV1\x00\x00"
MAGIC_V2 = b"MLKMV2\x00\x00"
HEADER_V1 = struct.Struct(">8sBB16sHQ")
HEADER_V2 = struct.Struct(">8sBH16sIIQ")
RECIPIENT_HDR = struct.Struct(">BH32s")
CHUNK_HDR = struct.Struct(">QBI")

TAG_BYTES = 32
DEK_BYTES = 32
NONCE_BYTES = 16
V1_BLOCK_BYTES = 4096
DEFAULT_CHUNK_SIZE = 65536
MAX_CHUNK_SIZE = 16 * 1024 * 1024
MAX_RECIPIENTS = 65535

_ALG_NAME_BY_ID: dict[int, str] = {
    pid: p.name for pid, p in PARAM_BY_ID.items()
}
_ALG_NAME_BY_ID[XWING_PARAM_ID] = XWING_NAME

_ALG_CT_BYTES_BY_ID: dict[int, int] = {
    pid: p.ct_bytes for pid, p in PARAM_BY_ID.items()
}
_ALG_CT_BYTES_BY_ID[XWING_PARAM_ID] = XWING_CT_BYTES


def _xor_bytes_fast(data: bytes, mask: bytes) -> bytes:
    if not data:
        return b""
    return (
        int.from_bytes(data, "little") ^ int.from_bytes(mask, "little")
    ).to_bytes(len(data), "little")


def _compute_tag(mac_key: bytes, authenticated_bytes: bytes) -> bytes:
    return hmac.new(mac_key, authenticated_bytes, hashlib.sha3_256).digest()


def _infer_alg_from_ek(ek: bytes, alg: str | MLKEMParams | None = None) -> tuple[int, str]:
    if alg is not None:
        if alg == XWING_NAME:
            return XWING_PARAM_ID, XWING_NAME
        p = resolve_params(alg)
        return p.param_id, p.name
    if len(ek) == XWING_PK_BYTES:
        return XWING_PARAM_ID, XWING_NAME
    if len(ek) in PARAM_BY_EK_SIZE:
        p = PARAM_BY_EK_SIZE[len(ek)]
        return p.param_id, p.name
    raise ValueError(f"cannot infer algorithm from {len(ek)}-byte encapsulation key")


def _ek_hash_from_sk(sk: bytes) -> tuple[int, bytes, bytes]:
    if len(sk) == XWING_SK_SEED_BYTES:
        pk, expanded = xwing_keygen_derand(sk)
        return XWING_PARAM_ID, hashlib.sha3_256(pk).digest(), expanded
    if len(sk) == XWING_SK_BYTES:
        dk_m = sk[: ML_KEM_768.dk_bytes]
        validate_decapsulation_key(dk_m, ML_KEM_768)
        pk_m = dk_m[ML_KEM_768.dk_pke_bytes : ML_KEM_768.dk_pke_bytes + ML_KEM_768.ek_bytes]
        pk_x = sk[ML_KEM_768.dk_bytes + 32 :]
        return XWING_PARAM_ID, hashlib.sha3_256(pk_m + pk_x).digest(), sk
    if len(sk) in PARAM_BY_DK_SIZE:
        p = PARAM_BY_DK_SIZE[len(sk)]
        validate_decapsulation_key(sk, p)
        ek = sk[p.dk_pke_bytes : p.dk_pke_bytes + p.ek_bytes]
        return p.param_id, hashlib.sha3_256(ek).digest(), sk
    raise ValueError(f"cannot infer algorithm from {len(sk)}-byte decapsulation key")


def _encaps_for_alg(ek: bytes, alg_id: int) -> tuple[bytes, bytes]:
    if alg_id == XWING_PARAM_ID:
        return xwing_encaps(ek)
    params = PARAM_BY_ID[alg_id]
    validate_encapsulation_key(ek, params)
    return ml_kem_encaps(ek, params)


def _decaps_for_alg(sk: bytes, ct: bytes, alg_id: int) -> bytes:
    if alg_id == XWING_PARAM_ID:
        return xwing_decaps(sk, ct)
    return ml_kem_decaps(sk, ct, PARAM_BY_ID[alg_id])


def _derive_v1_keys(shared_secret: bytes, nonce: bytes, param_id: int) -> tuple[bytes, bytes]:
    pid = bytes([param_id])
    enc_key = hashlib.sha3_256(b"MLKMV1:enc:" + pid + nonce + shared_secret).digest()
    mac_key = hashlib.sha3_256(b"MLKMV1:mac:" + pid + nonce + shared_secret).digest()
    return enc_key, mac_key


def _v1_xor_keystream(data: bytes, enc_key: bytes, nonce: bytes) -> bytes:
    out = bytearray()
    prefix = b"MLKMV1:ks:" + enc_key + nonce
    offset = 0
    counter = 0
    while offset < len(data):
        chunk = data[offset : offset + V1_BLOCK_BYTES]
        stream = hashlib.shake_256(prefix + counter.to_bytes(8, "big")).digest(len(chunk))
        out.extend(_xor_bytes_fast(chunk, stream))
        offset += len(chunk)
        counter += 1
    return bytes(out)


def seal_v1_bytes(
    plaintext: bytes, ek: bytes, params: str | MLKEMParams = "ML-KEM-768"
) -> bytes:
    p = resolve_params(params)
    shared_secret, ct = ml_kem_encaps(ek, p)
    nonce = secrets.token_bytes(NONCE_BYTES)
    enc_key, mac_key = _derive_v1_keys(shared_secret, nonce, p.param_id)
    header = HEADER_V1.pack(MAGIC_V1, p.param_id, 0, nonce, len(ct), len(plaintext))
    body = _v1_xor_keystream(plaintext, enc_key, nonce)
    envelope = header + ct + body
    return envelope + _compute_tag(mac_key, envelope)


def _parse_v1_header(blob: bytes) -> tuple[MLKEMParams, bytes, int, int]:
    if len(blob) < HEADER_V1.size + TAG_BYTES:
        raise ValueError("vault blob too short")
    magic, param_id, flags, nonce, ct_len, payload_len = HEADER_V1.unpack_from(blob, 0)
    if magic != MAGIC_V1:
        raise ValueError("invalid vault header magic")
    if flags != 0:
        raise ValueError(f"unsupported vault flags: {flags}")
    if param_id not in PARAM_BY_ID:
        raise ValueError(f"unknown vault parameter id: {param_id}")
    params = PARAM_BY_ID[param_id]
    if ct_len != params.ct_bytes:
        raise ValueError(f"expected ciphertext length {params.ct_bytes}, got {ct_len}")
    expected_total = HEADER_V1.size + ct_len + payload_len + TAG_BYTES
    if len(blob) != expected_total:
        raise ValueError(f"vault length mismatch: expected {expected_total}, got {len(blob)}")
    return params, nonce, ct_len, payload_len


def _open_v1_bytes(blob: bytes, dk: bytes) -> bytes:
    params, nonce, ct_len, _ = _parse_v1_header(blob)
    ct_start = HEADER_V1.size
    ct_end = ct_start + ct_len
    tag_start = len(blob) - TAG_BYTES
    ct = blob[ct_start:ct_end]
    body = blob[ct_end:tag_start]
    stored_tag = blob[tag_start:]
    shared_secret = ml_kem_decaps(dk, ct, params)
    enc_key, mac_key = _derive_v1_keys(shared_secret, nonce, params.param_id)
    expected_tag = _compute_tag(mac_key, blob[:tag_start])
    if not hmac.compare_digest(expected_tag, stored_tag):
        raise ValueError("vault authentication failed")
    return _v1_xor_keystream(body, enc_key, nonce)


def _derive_wrap_keys(
    shared_secret: bytes, alg_id: int, nonce: bytes, ek_hash: bytes
) -> tuple[bytes, bytes]:
    ctx = bytes([alg_id]) + nonce + ek_hash + shared_secret
    wrap_stream = hashlib.shake_256(b"MLKMV2:wrap:" + ctx).digest(DEK_BYTES)
    wrap_mac_key = hashlib.sha3_256(b"MLKMV2:wrapmac:" + ctx).digest()
    return wrap_stream, wrap_mac_key


def _derive_stream_keys(dek: bytes, nonce: bytes, transcript_hash: bytes) -> tuple[bytes, bytes]:
    enc_key = hashlib.sha3_256(b"MLKMV2:enc:" + dek + nonce + transcript_hash).digest()
    mac_key = hashlib.sha3_256(b"MLKMV2:mac:" + dek + nonce + transcript_hash).digest()
    return enc_key, mac_key


def _chunk_keystream(enc_key: bytes, nonce: bytes, chunk_idx: int, is_final: int, length: int) -> bytes:
    if length == 0:
        return b""
    seed = b"MLKMV2:chunk:" + enc_key + nonce + chunk_idx.to_bytes(8, "big") + bytes([is_final])
    return hashlib.shake_256(seed).digest(length)


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        part = fp.read(remaining)
        if not part:
            raise ValueError("unexpected end of vault stream")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def _normalize_recipients(
    recipients: Sequence[bytes | tuple[bytes, str | MLKEMParams | None]]
) -> list[tuple[bytes, int]]:
    if not recipients:
        raise ValueError("at least one recipient is required")
    if len(recipients) > MAX_RECIPIENTS:
        raise ValueError(f"too many recipients: {len(recipients)} > {MAX_RECIPIENTS}")
    normalized: list[tuple[bytes, int]] = []
    for item in recipients:
        if isinstance(item, tuple):
            ek, alg = item
        else:
            ek, alg = item, None
        alg_id, _ = _infer_alg_from_ek(ek, alg)
        normalized.append((ek, alg_id))
    return normalized


def seal_stream(
    in_fp: BinaryIO,
    out_fp: BinaryIO,
    recipients: Sequence[bytes | tuple[bytes, str | MLKEMParams | None]],
    payload_len: int,
    *,
    aad: bytes = b"",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    if payload_len < 0:
        raise ValueError("payload_len must be >= 0")
    if not (1 <= chunk_size <= MAX_CHUNK_SIZE):
        raise ValueError(f"chunk_size must be in 1..{MAX_CHUNK_SIZE}")
    norm = _normalize_recipients(recipients)
    nonce = secrets.token_bytes(NONCE_BYTES)
    dek = secrets.token_bytes(DEK_BYTES)
    header = HEADER_V2.pack(MAGIC_V2, 0, len(norm), nonce, chunk_size, len(aad), payload_len)

    aad_hash = hashlib.sha3_256(aad).digest()
    rec_hasher = hashlib.sha3_256()
    rec_entries: list[bytes] = []
    for ek, alg_id in norm:
        ss, ct = _encaps_for_alg(ek, alg_id)
        ek_hash = hashlib.sha3_256(ek).digest()
        wrap_stream, wrap_mac_key = _derive_wrap_keys(ss, alg_id, nonce, ek_hash)
        wrapped_dek = _xor_bytes_fast(dek, wrap_stream)
        entry_hdr = RECIPIENT_HDR.pack(alg_id, len(ct), ek_hash)
        commit_tag = _compute_tag(wrap_mac_key, header + aad_hash + entry_hdr + ct + wrapped_dek)
        entry = entry_hdr + ct + wrapped_dek + commit_tag
        rec_entries.append(entry)
        rec_hasher.update(entry)

    transcript_hash = hashlib.sha3_256(b"MLKMV2:ctx:" + header + aad_hash + rec_hasher.digest()).digest()
    enc_key, mac_key = _derive_stream_keys(dek, nonce, transcript_hash)

    out_fp.write(header)
    for entry in rec_entries:
        out_fp.write(entry)

    if payload_len == 0:
        chunk_hdr = CHUNK_HDR.pack(0, 1, 0)
        chunk_tag = _compute_tag(mac_key, transcript_hash + chunk_hdr)
        out_fp.write(chunk_hdr)
        out_fp.write(chunk_tag)
        return

    remaining = payload_len
    chunk_idx = 0
    while remaining > 0:
        to_read = min(chunk_size, remaining)
        plain_chunk = _read_exact(in_fp, to_read)
        remaining -= len(plain_chunk)
        is_final = 1 if remaining == 0 else 0
        ks = _chunk_keystream(enc_key, nonce, chunk_idx, is_final, len(plain_chunk))
        ct_chunk = _xor_bytes_fast(plain_chunk, ks)
        chunk_hdr = CHUNK_HDR.pack(chunk_idx, is_final, len(ct_chunk))
        chunk_tag = _compute_tag(mac_key, transcript_hash + chunk_hdr + ct_chunk)
        out_fp.write(chunk_hdr)
        out_fp.write(ct_chunk)
        out_fp.write(chunk_tag)
        chunk_idx += 1


def open_stream(
    in_fp: BinaryIO,
    out_fp: BinaryIO,
    sk: bytes,
    *,
    aad: bytes = b"",
) -> None:
    magic = in_fp.read(8)
    if len(magic) != 8:
        raise ValueError("vault stream too short")
    if magic == MAGIC_V1:
        if aad:
            raise ValueError("MLKMV1 does not support AAD")
        blob = magic + in_fp.read()
        out_fp.write(_open_v1_bytes(blob, sk))
        return
    if magic != MAGIC_V2:
        raise ValueError("invalid vault header magic")

    rest_header = _read_exact(in_fp, HEADER_V2.size - 8)
    header = magic + rest_header
    _, flags, recipient_count, nonce, chunk_size, aad_len, payload_len = HEADER_V2.unpack(header)
    if flags != 0:
        raise ValueError(f"unsupported vault flags: {flags}")
    if recipient_count < 1:
        raise ValueError("vault must contain at least one recipient")
    if not (1 <= chunk_size <= MAX_CHUNK_SIZE):
        raise ValueError(f"unsupported vault chunk_size: {chunk_size}")
    if len(aad) != aad_len:
        raise ValueError("vault authentication failed: AAD mismatch")

    sk_alg_id, sk_ek_hash, sk_resolved = _ek_hash_from_sk(sk)
    rec_hasher = hashlib.sha3_256()
    matched_entry: tuple[int, bytes, bytes, bytes, bytes, bytes] | None = None
    for _ in range(recipient_count):
        entry_hdr = _read_exact(in_fp, RECIPIENT_HDR.size)
        alg_id, ct_len, ek_hash = RECIPIENT_HDR.unpack(entry_hdr)
        if alg_id not in _ALG_CT_BYTES_BY_ID:
            raise ValueError(f"unknown recipient algorithm id: {alg_id}")
        expected_ct = _ALG_CT_BYTES_BY_ID[alg_id]
        if ct_len != expected_ct:
            raise ValueError(f"expected ciphertext length {expected_ct}, got {ct_len}")
        ct = _read_exact(in_fp, ct_len)
        wrapped_dek = _read_exact(in_fp, DEK_BYTES)
        commit_tag = _read_exact(in_fp, TAG_BYTES)
        rec_hasher.update(entry_hdr + ct + wrapped_dek + commit_tag)
        if matched_entry is None and alg_id == sk_alg_id and hmac.compare_digest(ek_hash, sk_ek_hash):
            matched_entry = (alg_id, ek_hash, entry_hdr, ct, wrapped_dek, commit_tag)

    if matched_entry is None:
        raise ValueError("no matching recipient key found in vault")

    aad_hash = hashlib.sha3_256(aad).digest()
    alg_id, ek_hash, entry_hdr, ct, wrapped_dek, commit_tag = matched_entry
    ss = _decaps_for_alg(sk_resolved, ct, alg_id)
    wrap_stream, wrap_mac_key = _derive_wrap_keys(ss, alg_id, nonce, ek_hash)
    expected_commit = _compute_tag(wrap_mac_key, header + aad_hash + entry_hdr + ct + wrapped_dek)
    if not hmac.compare_digest(expected_commit, commit_tag):
        raise ValueError("vault recipient key commitment failed")
    dek = _xor_bytes_fast(wrapped_dek, wrap_stream)

    transcript_hash = hashlib.sha3_256(b"MLKMV2:ctx:" + header + aad_hash + rec_hasher.digest()).digest()
    enc_key, mac_key = _derive_stream_keys(dek, nonce, transcript_hash)

    expected_idx = 0
    total_written = 0
    while True:
        chunk_hdr = _read_exact(in_fp, CHUNK_HDR.size)
        chunk_idx, is_final, chunk_len = CHUNK_HDR.unpack(chunk_hdr)
        if chunk_idx != expected_idx:
            raise ValueError(f"chunk order mismatch: expected {expected_idx}, got {chunk_idx}")
        if is_final not in (0, 1):
            raise ValueError(f"invalid chunk final flag: {is_final}")
        if chunk_len > chunk_size:
            raise ValueError(f"chunk length {chunk_len} exceeds header chunk_size {chunk_size}")
        ct_chunk = _read_exact(in_fp, chunk_len)
        stored_tag = _read_exact(in_fp, TAG_BYTES)
        expected_tag = _compute_tag(mac_key, transcript_hash + chunk_hdr + ct_chunk)
        if not hmac.compare_digest(expected_tag, stored_tag):
            raise ValueError("vault chunk authentication failed")
        ks = _chunk_keystream(enc_key, nonce, chunk_idx, is_final, chunk_len)
        out_fp.write(_xor_bytes_fast(ct_chunk, ks))
        total_written += chunk_len
        expected_idx += 1
        if is_final == 1:
            break

    trailing = in_fp.read(1)
    if trailing:
        raise ValueError("unexpected trailing bytes after final chunk")
    if total_written != payload_len:
        raise ValueError(f"payload length mismatch: expected {payload_len}, got {total_written}")


def seal_bytes_multi(
    plaintext: bytes,
    recipients: Sequence[bytes | tuple[bytes, str | MLKEMParams | None]],
    *,
    aad: bytes = b"",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> bytes:
    buf = io.BytesIO()
    seal_stream(io.BytesIO(plaintext), buf, recipients, len(plaintext), aad=aad, chunk_size=chunk_size)
    return buf.getvalue()


def seal_bytes(
    plaintext: bytes,
    ek: bytes,
    params: str | MLKEMParams | None = None,
    *,
    aad: bytes = b"",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> bytes:
    return seal_bytes_multi(plaintext, [(ek, params)], aad=aad, chunk_size=chunk_size)


def open_bytes(blob: bytes, sk: bytes, *, aad: bytes = b"") -> bytes:
    out = io.BytesIO()
    open_stream(io.BytesIO(blob), out, sk, aad=aad)
    return out.getvalue()


def inspect_bytes(blob: bytes) -> dict[str, Any]:
    if len(blob) < 8:
        raise ValueError("vault blob too short")
    magic = blob[:8]
    if magic == MAGIC_V1:
        params, nonce, ct_len, payload_len = _parse_v1_header(blob)
        return {
            "format": "MLKMV1",
            "algorithm": params.name,
            "header_bytes": HEADER_V1.size,
            "ct_bytes": ct_len,
            "payload_bytes": payload_len,
            "tag_bytes": TAG_BYTES,
            "total_bytes": len(blob),
            "nonce_hex": nonce.hex(),
        }
    if magic == MAGIC_V2:
        info = inspect_stream(io.BytesIO(blob))
        info["total_bytes"] = len(blob)
        return info
    raise ValueError("invalid vault header magic")


def inspect_stream(in_fp: BinaryIO) -> dict[str, Any]:
    magic = _read_exact(in_fp, 8)
    if magic == MAGIC_V1:
        blob = magic + in_fp.read()
        return inspect_bytes(blob)
    if magic != MAGIC_V2:
        raise ValueError("invalid vault header magic")
    header = magic + _read_exact(in_fp, HEADER_V2.size - 8)
    _, flags, recipient_count, nonce, chunk_size, aad_len, payload_len = HEADER_V2.unpack(header)
    if flags != 0:
        raise ValueError(f"unsupported vault flags: {flags}")
    if recipient_count < 1:
        raise ValueError("vault must contain at least one recipient")
    recipients_meta: list[dict[str, Any]] = []
    for _ in range(recipient_count):
        entry_hdr = _read_exact(in_fp, RECIPIENT_HDR.size)
        alg_id, ct_len, ek_hash = RECIPIENT_HDR.unpack(entry_hdr)
        if alg_id not in _ALG_CT_BYTES_BY_ID:
            raise ValueError(f"unknown recipient algorithm id: {alg_id}")
        _read_exact(in_fp, ct_len + DEK_BYTES + TAG_BYTES)
        recipients_meta.append(
            {
                "algorithm": _ALG_NAME_BY_ID[alg_id],
                "ct_bytes": ct_len,
                "ek_sha3_256": ek_hash.hex(),
            }
        )
    alg_summary = (
        recipients_meta[0]["algorithm"]
        if recipient_count == 1
        else "MULTI"
    )
    return {
        "format": "MLKMV2",
        "algorithm": alg_summary,
        "header_bytes": HEADER_V2.size,
        "recipient_count": recipient_count,
        "recipients": recipients_meta,
        "chunk_size": chunk_size,
        "aad_bytes": aad_len,
        "payload_bytes": payload_len,
        "tag_bytes": TAG_BYTES,
        "nonce_hex": nonce.hex(),
    }


def seal_file_multi(
    in_path: str | Path,
    out_path: str | Path,
    recipients: Sequence[bytes | tuple[bytes, str | MLKEMParams | None]],
    *,
    aad: bytes = b"",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    src = Path(in_path)
    payload_len = src.stat().st_size
    with src.open("rb") as in_fp, Path(out_path).open("wb") as out_fp:
        seal_stream(in_fp, out_fp, recipients, payload_len, aad=aad, chunk_size=chunk_size)


def seal_file(
    in_path: str | Path,
    out_path: str | Path,
    ek: bytes,
    params: str | MLKEMParams | None = None,
    *,
    aad: bytes = b"",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    seal_file_multi(in_path, out_path, [(ek, params)], aad=aad, chunk_size=chunk_size)


def open_file(
    in_path: str | Path,
    out_path: str | Path,
    sk: bytes,
    *,
    aad: bytes = b"",
) -> None:
    out_file = Path(out_path)
    try:
        with Path(in_path).open("rb") as in_fp, out_file.open("wb") as out_fp:
            open_stream(in_fp, out_fp, sk, aad=aad)
    except Exception:
        if out_file.exists():
            out_file.unlink()
        raise


def inspect_file(in_path: str | Path) -> dict[str, Any]:
    path = Path(in_path)
    with path.open("rb") as fp:
        info = inspect_stream(fp)
    info["total_bytes"] = path.stat().st_size
    return info
