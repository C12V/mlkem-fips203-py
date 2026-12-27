import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from .kem import (
    decaps_internal,
    encaps_internal,
    keygen_internal,
    ml_kem_decaps,
    ml_kem_encaps,
    ml_kem_keygen,
)
from .params import ML_KEM_768
from .sampling import prf, sample_poly_cbd
from .x25519 import x25519, x25519_base, x25519_shared
from .xwing import xwing_decaps, xwing_encaps_derand, xwing_keygen_derand

_DEFAULT_VECTORS_DIR = Path(__file__).resolve().parent.parent / "tests" / "vectors"

RFC7748_VECTORS = (
    (
        "a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4",
        "e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c",
        "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552",
    ),
    (
        "4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d",
        "e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493",
        "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957",
    ),
)

LOW_ORDER_POINTS = (
    bytes(32),
    bytes([1]) + bytes(31),
    bytes.fromhex("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800"),
    bytes.fromhex("5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157"),
    bytes.fromhex("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f"),
    bytes.fromhex("edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f"),
    bytes.fromhex("eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f"),
)


def check_fips203_kat(vectors_path: Path | None = None) -> dict[str, Any]:
    path = vectors_path or (_DEFAULT_VECTORS_DIR / "nist_fips203_acvp.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    passed = 0
    total = 0
    for tc in data["keyGen"]:
        total += 1
        ek, dk = keygen_internal(
            bytes.fromhex(tc["d"]), bytes.fromhex(tc["z"]), tc["parameterSet"]
        )
        if ek.hex().upper() == tc["ek"].upper() and dk.hex().upper() == tc["dk"].upper():
            passed += 1
    for tc in data["encapDecap"]:
        total += 1
        if tc["function"] == "encapsulation":
            ss, ct = encaps_internal(
                bytes.fromhex(tc["ek"]), bytes.fromhex(tc["m"]), tc["parameterSet"]
            )
            if ct.hex().upper() == tc["c"].upper() and ss.hex().upper() == tc["k"].upper():
                passed += 1
        elif tc["function"] == "decapsulation":
            ss = decaps_internal(
                bytes.fromhex(tc["dk"]), bytes.fromhex(tc["c"]), tc["parameterSet"]
            )
            if ss.hex().upper() == tc["k"].upper():
                passed += 1
    return {"name": "FIPS-203 ACVP KAT", "passed": passed, "total": total, "ok": passed == total}


def check_rfc7748() -> dict[str, Any]:
    passed = 0
    total = len(RFC7748_VECTORS) + 3 + len(LOW_ORDER_POINTS)

    for k_hex, u_hex, exp_hex in RFC7748_VECTORS:
        if x25519(bytes.fromhex(k_hex), bytes.fromhex(u_hex)).hex() == exp_hex:
            passed += 1

    k = bytes.fromhex("09" + "00" * 31)
    u = k
    iter_1_ok = False
    iter_1000_ok = False
    for i in range(1, 1001):
        res = x25519(k, u)
        u = k
        k = res
        if i == 1:
            iter_1_ok = (
                k.hex() == "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079"
            )
        if i == 1000:
            iter_1000_ok = (
                k.hex() == "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51"
            )
    if iter_1_ok:
        passed += 1
    if iter_1000_ok:
        passed += 1

    a_sk = bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    b_sk = bytes.fromhex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
    a_pk = x25519_base(a_sk)
    b_pk = x25519_base(b_sk)
    ss_a = x25519_shared(a_sk, b_pk)
    ss_b = x25519_shared(b_sk, a_pk)
    if (
        a_pk.hex() == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
        and b_pk.hex() == "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
        and ss_a == ss_b
        and ss_a.hex() == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
    ):
        passed += 1

    for pt in LOW_ORDER_POINTS:
        try:
            x25519_shared(a_sk, pt)
        except ValueError:
            passed += 1

    return {"name": "RFC-7748 X25519", "passed": passed, "total": total, "ok": passed == total}


def check_xwing_kat(vectors_path: Path | None = None) -> dict[str, Any]:
    path = vectors_path or (_DEFAULT_VECTORS_DIR / "xwing_cfrg_vectors.json")
    vectors = json.loads(path.read_text(encoding="utf-8"))
    passed = 0
    total = len(vectors)
    for tc in vectors:
        seed = bytes.fromhex(tc["seed"])
        eseed = bytes.fromhex(tc["eseed"])
        exp_pk = bytes.fromhex(tc["pk"])
        exp_ct = bytes.fromhex(tc["ct"])
        exp_ss = bytes.fromhex(tc["ss"])
        pk, sk = xwing_keygen_derand(seed)
        ss, ct = xwing_encaps_derand(pk, eseed)
        if (
            pk == exp_pk
            and ct == exp_ct
            and ss == exp_ss
            and xwing_decaps(sk, ct) == exp_ss
            and xwing_decaps(seed, ct) == exp_ss
        ):
            passed += 1
    return {"name": "IETF CFRG X-Wing KAT", "passed": passed, "total": total, "ok": passed == total}


def check_cbd_chi_squared(samples_per_eta: int = 32) -> dict[str, Any]:
    # Critical chi-square values at alpha=0.001 (df=4 for eta=2: 18.47, df=6 for eta=3: 22.46)
    limits = {2: 18.47, 3: 22.46}
    details: dict[str, float] = {}
    ok = True
    for eta in (2, 3):
        counts = {x: 0 for x in range(-eta, eta + 1)}
        seed = bytes([0x40 + eta]) * 32
        total_coeffs = 0
        for counter in range(samples_per_eta):
            poly = sample_poly_cbd(prf(eta, seed, counter), eta)
            for c in poly:
                centered = c if c <= 1664 else c - 3329
                counts[centered] += 1
                total_coeffs += 1
        chi2 = 0.0
        denom = float(1 << (2 * eta))
        for x, obs in counts.items():
            expected = total_coeffs * (math.comb(2 * eta, x + eta) / denom)
            chi2 += ((obs - expected) ** 2) / expected
        details[f"eta_{eta}_chi2"] = round(chi2, 4)
        if chi2 > limits[eta]:
            ok = False
    return {
        "name": "CBD Chi-Squared",
        "ok": ok,
        "details": details,
        "limits": {"eta_2": limits[2], "eta_3": limits[3]},
    }


def check_decaps_timing_welch(rounds: int = 60) -> dict[str, Any]:
    ek, dk = ml_kem_keygen(ML_KEM_768)
    _, valid_ct = ml_kem_encaps(ek, ML_KEM_768)
    tampered_buf = bytearray(valid_ct)
    tampered_buf[0] ^= 0x01
    bad_ct = bytes(tampered_buf)

    for _ in range(10):
        ml_kem_decaps(dk, valid_ct, ML_KEM_768)
        ml_kem_decaps(dk, bad_ct, ML_KEM_768)

    valid_ns: list[float] = []
    bad_ns: list[float] = []
    for i in range(rounds):
        if i & 1:
            t0 = time.perf_counter_ns()
            ml_kem_decaps(dk, bad_ct, ML_KEM_768)
            bad_ns.append(float(time.perf_counter_ns() - t0))
            t0 = time.perf_counter_ns()
            ml_kem_decaps(dk, valid_ct, ML_KEM_768)
            valid_ns.append(float(time.perf_counter_ns() - t0))
        else:
            t0 = time.perf_counter_ns()
            ml_kem_decaps(dk, valid_ct, ML_KEM_768)
            valid_ns.append(float(time.perf_counter_ns() - t0))
            t0 = time.perf_counter_ns()
            ml_kem_decaps(dk, bad_ct, ML_KEM_768)
            bad_ns.append(float(time.perf_counter_ns() - t0))

    m1 = statistics.fmean(valid_ns)
    m2 = statistics.fmean(bad_ns)
    v1 = statistics.variance(valid_ns)
    v2 = statistics.variance(bad_ns)
    se = math.sqrt((v1 / len(valid_ns)) + (v2 / len(bad_ns)))
    t_stat = (m1 - m2) / se if se > 0 else 0.0
    return {
        "name": "Welch t-test (decaps valid vs tampered)",
        "rounds": rounds,
        "valid_mean_ms": round(m1 / 1e6, 3),
        "tampered_mean_ms": round(m2 / 1e6, 3),
        "t_stat": round(t_stat, 3),
        "within_threshold": abs(t_stat) < 4.5,
        "note": "informational only; CPython bigints, GC and OS scheduling are not constant-time",
    }


def run_audit(timing_rounds: int = 60) -> dict[str, Any]:
    kat = check_fips203_kat()
    rfc = check_rfc7748()
    xwing = check_xwing_kat()
    cbd = check_cbd_chi_squared()
    timing = check_decaps_timing_welch(timing_rounds)
    ok = bool(kat["ok"] and rfc["ok"] and xwing["ok"] and cbd["ok"])
    return {
        "ok": ok,
        "fips203_kat": kat,
        "rfc7748": rfc,
        "xwing_kat": xwing,
        "cbd": cbd,
        "timing": timing,
    }
