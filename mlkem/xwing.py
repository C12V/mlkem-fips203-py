import hashlib
import secrets

from .kem import (
    decaps_internal,
    encaps_internal,
    keygen_internal,
    validate_decapsulation_key,
    validate_encapsulation_key,
)
from .params import ML_KEM_768
from .x25519 import KEY_BYTES as X25519_KEY_BYTES, x25519_base, x25519_shared

XWING_NAME = "X-Wing"
XWING_PARAM_ID = 4
# RFC/draft-connolly-cfrg-xwing-kem domain separator ("\.//^\")
XWING_LABEL = b"\x5c\x2e\x2f\x2f\x5e\x5c"
XWING_PK_BYTES = ML_KEM_768.ek_bytes + X25519_KEY_BYTES
XWING_SK_SEED_BYTES = 32
XWING_SK_BYTES = ML_KEM_768.dk_bytes + X25519_KEY_BYTES + X25519_KEY_BYTES
XWING_CT_BYTES = ML_KEM_768.ct_bytes + X25519_KEY_BYTES
XWING_SS_BYTES = 32


def xwing_combiner(ss_m: bytes, ss_x: bytes, ct_x: bytes, pk_x: bytes) -> bytes:
    if (
        len(ss_m) != 32
        or len(ss_x) != 32
        or len(ct_x) != X25519_KEY_BYTES
        or len(pk_x) != X25519_KEY_BYTES
    ):
        raise ValueError("X-Wing combiner inputs must be 32 bytes each")
    return hashlib.sha3_256(ss_m + ss_x + ct_x + pk_x + XWING_LABEL).digest()


def validate_xwing_pk(pk: bytes) -> None:
    if len(pk) != XWING_PK_BYTES:
        raise ValueError(f"X-Wing public key must be {XWING_PK_BYTES} bytes, got {len(pk)}")
    validate_encapsulation_key(pk[: ML_KEM_768.ek_bytes], ML_KEM_768)


def validate_xwing_sk(sk: bytes) -> None:
    if len(sk) == XWING_SK_SEED_BYTES:
        return
    if len(sk) != XWING_SK_BYTES:
        raise ValueError(
            f"X-Wing secret key must be {XWING_SK_SEED_BYTES} or {XWING_SK_BYTES} bytes, got {len(sk)}"
        )
    validate_decapsulation_key(sk[: ML_KEM_768.dk_bytes], ML_KEM_768)


def xwing_keygen_derand(seed32: bytes) -> tuple[bytes, bytes]:
    if len(seed32) != XWING_SK_SEED_BYTES:
        raise ValueError(f"X-Wing seed must be {XWING_SK_SEED_BYTES} bytes, got {len(seed32)}")
    expanded = hashlib.shake_256(seed32).digest(96)
    d = expanded[:32]
    z = expanded[32:64]
    sk_x = expanded[64:96]
    pk_x = x25519_base(sk_x)
    pk_m, dk_m = keygen_internal(d, z, ML_KEM_768)
    return pk_m + pk_x, dk_m + sk_x + pk_x


def xwing_expand_key(seed32: bytes) -> tuple[bytes, bytes]:
    return xwing_keygen_derand(seed32)


def xwing_keygen() -> tuple[bytes, bytes]:
    return xwing_keygen_derand(secrets.token_bytes(XWING_SK_SEED_BYTES))


def xwing_encaps_derand(pk: bytes, eseed64: bytes) -> tuple[bytes, bytes]:
    validate_xwing_pk(pk)
    if len(eseed64) != 64:
        raise ValueError(f"X-Wing encapsulation seed must be 64 bytes, got {len(eseed64)}")
    pk_m = pk[: ML_KEM_768.ek_bytes]
    pk_x = pk[ML_KEM_768.ek_bytes :]
    m = eseed64[:32]
    ek_x = eseed64[32:64]
    ct_x = x25519_base(ek_x)
    ss_x = x25519_shared(ek_x, pk_x)
    ss_m, ct_m = encaps_internal(pk_m, m, ML_KEM_768)
    return xwing_combiner(ss_m, ss_x, ct_x, pk_x), ct_m + ct_x


def xwing_encaps(pk: bytes) -> tuple[bytes, bytes]:
    return xwing_encaps_derand(pk, secrets.token_bytes(64))


def xwing_decaps(sk: bytes, ct: bytes) -> bytes:
    if len(ct) != XWING_CT_BYTES:
        raise ValueError(f"X-Wing ciphertext must be {XWING_CT_BYTES} bytes, got {len(ct)}")
    if len(sk) == XWING_SK_SEED_BYTES:
        _, sk = xwing_keygen_derand(sk)
    elif len(sk) != XWING_SK_BYTES:
        raise ValueError(
            f"X-Wing secret key must be {XWING_SK_SEED_BYTES} or {XWING_SK_BYTES} bytes, got {len(sk)}"
        )
    dk_m_len = ML_KEM_768.dk_bytes
    dk_m = sk[:dk_m_len]
    sk_x = sk[dk_m_len : dk_m_len + X25519_KEY_BYTES]
    pk_x = sk[dk_m_len + X25519_KEY_BYTES :]
    ct_m = ct[: ML_KEM_768.ct_bytes]
    ct_x = ct[ML_KEM_768.ct_bytes :]
    ss_m = decaps_internal(dk_m, ct_m, ML_KEM_768)
    ss_x = x25519_shared(sk_x, ct_x)
    return xwing_combiner(ss_m, ss_x, ct_x, pk_x)
