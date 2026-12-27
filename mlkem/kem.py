import hmac
import secrets

from .encoding import check_modulus_encoding
from .kpke import kpke_decrypt, kpke_encrypt, kpke_keygen
from .params import MLKEMParams, resolve_params
from .sampling import g_hash, h_hash, j_hash


def _select_secret(match: bool, primary: bytes, fallback: bytes) -> bytes:
    mask = (-int(match)) & 0xFF
    inv_mask = mask ^ 0xFF
    return bytes((a & mask) | (b & inv_mask) for a, b in zip(primary, fallback, strict=True))


def validate_encapsulation_key(ek: bytes, params: str | MLKEMParams) -> None:
    p = resolve_params(params)
    if len(ek) != p.ek_bytes:
        raise ValueError(f"{p.name} encapsulation key must be {p.ek_bytes} bytes, got {len(ek)}")
    if not check_modulus_encoding(ek, p.k):
        raise ValueError(f"{p.name} encapsulation key contains coefficient >= 3329")


def validate_decapsulation_key(dk: bytes, params: str | MLKEMParams) -> None:
    p = resolve_params(params)
    if len(dk) != p.dk_bytes:
        raise ValueError(f"{p.name} decapsulation key must be {p.dk_bytes} bytes, got {len(dk)}")
    pke_len = p.dk_pke_bytes
    ek_end = pke_len + p.ek_bytes
    dk_pke = dk[:pke_len]
    ek = dk[pke_len:ek_end]
    stored_hash = dk[ek_end : ek_end + 32]
    if not check_modulus_encoding(ek, p.k):
        raise ValueError(f"{p.name} decapsulation key contains ek coefficient >= 3329")
    if not check_modulus_encoding(dk_pke, p.k):
        raise ValueError(f"{p.name} decapsulation key contains dk_pke coefficient >= 3329")
    if not hmac.compare_digest(h_hash(ek), stored_hash):
        raise ValueError(f"{p.name} decapsulation key failed H(ek) integrity check")


def validate_ciphertext(ct: bytes, params: str | MLKEMParams) -> None:
    p = resolve_params(params)
    if len(ct) != p.ct_bytes:
        raise ValueError(f"{p.name} ciphertext must be {p.ct_bytes} bytes, got {len(ct)}")


def keygen_internal(d: bytes, z: bytes, params: str | MLKEMParams) -> tuple[bytes, bytes]:
    p = resolve_params(params)
    if len(d) != 32 or len(z) != 32:
        raise ValueError("seeds d and z must be 32 bytes each")
    ek_pke, dk_pke = kpke_keygen(d, p)
    ek = ek_pke
    dk = dk_pke + ek + h_hash(ek) + z
    return ek, dk


def encaps_internal(ek: bytes, m: bytes, params: str | MLKEMParams) -> tuple[bytes, bytes]:
    p = resolve_params(params)
    validate_encapsulation_key(ek, p)
    if len(m) != 32:
        raise ValueError(f"randomness m must be 32 bytes, got {len(m)}")
    shared_secret, coins = g_hash(m + h_hash(ek))
    ct = kpke_encrypt(ek, m, coins, p)
    return shared_secret, ct


def decaps_internal(dk: bytes, ct: bytes, params: str | MLKEMParams) -> bytes:
    p = resolve_params(params)
    validate_decapsulation_key(dk, p)
    validate_ciphertext(ct, p)
    pke_len = p.dk_pke_bytes
    ek_end = pke_len + p.ek_bytes
    dk_pke = dk[:pke_len]
    ek_pke = dk[pke_len:ek_end]
    h_ek = dk[ek_end : ek_end + 32]
    z = dk[ek_end + 32 :]
    m_prime = kpke_decrypt(dk_pke, ct, p)
    k_prime, r_prime = g_hash(m_prime + h_ek)
    k_bar = j_hash(z + ct)
    ct_prime = kpke_encrypt(ek_pke, m_prime, r_prime, p)
    # Implicit rejection avoids leaking decryption failures as an oracle
    match = hmac.compare_digest(ct, ct_prime)
    return _select_secret(match, k_prime, k_bar)


def keygen_seed() -> bytes:
    return secrets.token_bytes(64)


def expand_decapsulation_key(
    seed64: bytes, params: str | MLKEMParams = "ML-KEM-768"
) -> tuple[bytes, bytes]:
    if len(seed64) != 64:
        raise ValueError(f"seed key must be 64 bytes, got {len(seed64)}")
    return keygen_internal(seed64[:32], seed64[32:], params)


def ml_kem_keygen(params: str | MLKEMParams = "ML-KEM-768") -> tuple[bytes, bytes]:
    p = resolve_params(params)
    return expand_decapsulation_key(keygen_seed(), p)


def ml_kem_encaps(ek: bytes, params: str | MLKEMParams = "ML-KEM-768") -> tuple[bytes, bytes]:
    p = resolve_params(params)
    return encaps_internal(ek, secrets.token_bytes(32), p)


def ml_kem_decaps(
    dk: bytes, ct: bytes, params: str | MLKEMParams = "ML-KEM-768"
) -> bytes:
    p = resolve_params(params)
    return decaps_internal(dk, ct, p)
