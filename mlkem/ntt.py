from .params import INV_128, N, Q, ZETA


def bit_rev7(x: int) -> int:
    result = 0
    for _ in range(7):
        result = (result << 1) | (x & 1)
        x >>= 1
    return result


ZETAS: tuple[int, ...] = tuple(pow(ZETA, bit_rev7(k), Q) for k in range(128))
GAMMAS: tuple[int, ...] = tuple(pow(ZETA, 2 * bit_rev7(i) + 1, Q) for i in range(128))


def ntt(f: list[int]) -> list[int]:
    if len(f) != N:
        raise ValueError(f"expected {N} coefficients, got {len(f)}")
    f_hat = [c % Q for c in f]
    i = 1
    length = 128
    while length >= 2:
        start = 0
        while start < N:
            zeta = ZETAS[i]
            i += 1
            for j in range(start, start + length):
                t = (zeta * f_hat[j + length]) % Q
                f_hat[j + length] = (f_hat[j] - t) % Q
                f_hat[j] = (f_hat[j] + t) % Q
            start += 2 * length
        length >>= 1
    return f_hat


def ntt_inv(f_hat: list[int]) -> list[int]:
    if len(f_hat) != N:
        raise ValueError(f"expected {N} coefficients, got {len(f_hat)}")
    f = [c % Q for c in f_hat]
    i = 127
    length = 2
    while length <= 128:
        start = 0
        while start < N:
            zeta = ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % Q
                f[j + length] = (zeta * (f[j + length] - t)) % Q
            start += 2 * length
        length <<= 1
    return [(c * INV_128) % Q for c in f]


def base_case_multiply(a0: int, a1: int, b0: int, b1: int, gamma: int) -> tuple[int, int]:
    c0 = (a0 * b0 + a1 * b1 * gamma) % Q
    c1 = (a0 * b1 + a1 * b0) % Q
    return c0, c1


def multiply_ntts(f_hat: list[int], g_hat: list[int]) -> list[int]:
    if len(f_hat) != N or len(g_hat) != N:
        raise ValueError(f"expected polynomials of length {N}")
    h = [0] * N
    for i in range(128):
        idx = 2 * i
        c0, c1 = base_case_multiply(
            f_hat[idx], f_hat[idx + 1], g_hat[idx], g_hat[idx + 1], GAMMAS[i]
        )
        h[idx] = c0
        h[idx + 1] = c1
    return h


def poly_add(a: list[int], b: list[int]) -> list[int]:
    return [(x + y) % Q for x, y in zip(a, b, strict=True)]


def poly_sub(a: list[int], b: list[int]) -> list[int]:
    return [(x - y) % Q for x, y in zip(a, b, strict=True)]


def vec_add(u: list[list[int]], v: list[list[int]]) -> list[list[int]]:
    return [poly_add(a, b) for a, b in zip(u, v, strict=True)]


def vec_ntt(vec: list[list[int]]) -> list[list[int]]:
    return [ntt(p) for p in vec]


def vec_ntt_inv(vec: list[list[int]]) -> list[list[int]]:
    return [ntt_inv(p) for p in vec]


def vec_dot(u_hat: list[list[int]], v_hat: list[list[int]]) -> list[int]:
    acc = [0] * N
    for a, b in zip(u_hat, v_hat, strict=True):
        prod = multiply_ntts(a, b)
        acc = poly_add(acc, prod)
    return acc


def mat_vec_mul(mat: list[list[list[int]]], vec_hat: list[list[int]]) -> list[list[int]]:
    return [vec_dot(row, vec_hat) for row in mat]


def mat_transpose_vec_mul(
    mat: list[list[list[int]]], vec_hat: list[list[int]]
) -> list[list[int]]:
    k = len(mat)
    out: list[list[int]] = []
    for i in range(k):
        acc = [0] * N
        for j in range(k):
            acc = poly_add(acc, multiply_ntts(mat[j][i], vec_hat[j]))
        out.append(acc)
    return out
