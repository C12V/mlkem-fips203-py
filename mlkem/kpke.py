from .encoding import byte_decode, byte_encode, compress_poly, decompress_poly
from .ntt import (
    mat_transpose_vec_mul,
    mat_vec_mul,
    ntt_inv,
    poly_add,
    poly_sub,
    vec_add,
    vec_dot,
    vec_ntt,
    vec_ntt_inv,
)
from .params import MLKEMParams
from .sampling import g_hash, prf, sample_ntt, sample_poly_cbd


def _expand_matrix(rho: bytes, k: int) -> list[list[list[int]]]:
    # FIPS 203 Alg. 13/14 indexes XOF domain as rho || j || i for A_hat[i][j]
    return [
        [sample_ntt(rho + bytes([j, i])) for j in range(k)]
        for i in range(k)
    ]


def kpke_keygen(d: bytes, params: MLKEMParams) -> tuple[bytes, bytes]:
    if len(d) != 32:
        raise ValueError(f"seed d must be 32 bytes, got {len(d)}")
    rho, sigma = g_hash(d + bytes([params.k]))
    a_hat = _expand_matrix(rho, params.k)
    counter = 0
    s: list[list[int]] = []
    for _ in range(params.k):
        s.append(sample_poly_cbd(prf(params.eta1, sigma, counter), params.eta1))
        counter += 1
    e: list[list[int]] = []
    for _ in range(params.k):
        e.append(sample_poly_cbd(prf(params.eta1, sigma, counter), params.eta1))
        counter += 1
    s_hat = vec_ntt(s)
    e_hat = vec_ntt(e)
    t_hat = vec_add(mat_vec_mul(a_hat, s_hat), e_hat)
    ek_pke = b"".join(byte_encode(t_hat[i], 12) for i in range(params.k)) + rho
    dk_pke = b"".join(byte_encode(s_hat[i], 12) for i in range(params.k))
    return ek_pke, dk_pke


def kpke_encrypt(ek_pke: bytes, m: bytes, r: bytes, params: MLKEMParams) -> bytes:
    if len(ek_pke) != params.ek_bytes:
        raise ValueError(f"expected ek_pke of {params.ek_bytes} bytes, got {len(ek_pke)}")
    if len(m) != 32:
        raise ValueError(f"message must be 32 bytes, got {len(m)}")
    if len(r) != 32:
        raise ValueError(f"randomness must be 32 bytes, got {len(r)}")
    k = params.k
    t_hat = [byte_decode(ek_pke[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    rho = ek_pke[384 * k :]
    a_hat = _expand_matrix(rho, k)
    counter = 0
    y: list[list[int]] = []
    for _ in range(k):
        y.append(sample_poly_cbd(prf(params.eta1, r, counter), params.eta1))
        counter += 1
    e1: list[list[int]] = []
    for _ in range(k):
        e1.append(sample_poly_cbd(prf(params.eta2, r, counter), params.eta2))
        counter += 1
    e2 = sample_poly_cbd(prf(params.eta2, r, counter), params.eta2)
    y_hat = vec_ntt(y)
    u = vec_add(vec_ntt_inv(mat_transpose_vec_mul(a_hat, y_hat)), e1)
    mu = decompress_poly(byte_decode(m, 1), 1)
    v = poly_add(poly_add(ntt_inv(vec_dot(t_hat, y_hat)), e2), mu)
    c1 = b"".join(byte_encode(compress_poly(u[i], params.du), params.du) for i in range(k))
    c2 = byte_encode(compress_poly(v, params.dv), params.dv)
    return c1 + c2


def kpke_decrypt(dk_pke: bytes, c: bytes, params: MLKEMParams) -> bytes:
    if len(dk_pke) != params.dk_pke_bytes:
        raise ValueError(f"expected dk_pke of {params.dk_pke_bytes} bytes, got {len(dk_pke)}")
    if len(c) != params.ct_bytes:
        raise ValueError(f"expected ciphertext of {params.ct_bytes} bytes, got {len(c)}")
    k = params.k
    du_bytes = 32 * params.du
    c1_len = du_bytes * k
    u_prime = [
        decompress_poly(byte_decode(c[du_bytes * i : du_bytes * (i + 1)], params.du), params.du)
        for i in range(k)
    ]
    v_prime = decompress_poly(byte_decode(c[c1_len:], params.dv), params.dv)
    s_hat = [byte_decode(dk_pke[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    w = poly_sub(v_prime, ntt_inv(vec_dot(s_hat, vec_ntt(u_prime))))
    return byte_encode(compress_poly(w, 1), 1)
