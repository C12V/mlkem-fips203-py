import io
import json
import os
import random
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from mlkem import cli
from mlkem.audit import LOW_ORDER_POINTS, run_audit
from mlkem.encoding import (
    byte_decode,
    byte_encode,
    check_modulus_encoding,
    compress,
    decompress,
)
from mlkem.kem import (
    decaps_internal,
    encaps_internal,
    expand_decapsulation_key,
    keygen_internal,
    keygen_seed,
    ml_kem_decaps,
    ml_kem_encaps,
    ml_kem_keygen,
    validate_decapsulation_key,
    validate_encapsulation_key,
)
from mlkem.kpke import kpke_decrypt, kpke_encrypt, kpke_keygen
from mlkem.ntt import (
    GAMMAS,
    base_case_multiply,
    multiply_ntts,
    ntt,
    ntt_inv,
    poly_add,
)
from mlkem.params import INV_128, ML_KEM_512, ML_KEM_768, ML_KEM_1024, N, Q, ZETA
from mlkem.sampling import h_hash, j_hash, prf, sample_ntt, sample_poly_cbd
from mlkem.vault import (
    CHUNK_HDR,
    DEK_BYTES,
    HEADER_V2,
    RECIPIENT_HDR,
    TAG_BYTES,
    inspect_bytes,
    open_bytes,
    seal_bytes,
    seal_bytes_multi,
    seal_v1_bytes,
)
from mlkem.x25519 import clamp_scalar, x25519, x25519_base, x25519_shared
from mlkem.xwing import (
    XWING_CT_BYTES,
    XWING_LABEL,
    XWING_PK_BYTES,
    XWING_SK_BYTES,
    XWING_SK_SEED_BYTES,
    XWING_SS_BYTES,
    xwing_combiner,
    xwing_decaps,
    xwing_encaps,
    xwing_encaps_derand,
    xwing_keygen,
    xwing_keygen_derand,
)

VECTORS_DIR = Path(__file__).resolve().parent / "vectors"


def _schoolbook_negacyclic_mul(a: list[int], b: list[int]) -> list[int]:
    out = [0] * N
    for i in range(N):
        ai = a[i]
        for j in range(N):
            idx = i + j
            if idx < N:
                out[idx] = (out[idx] + ai * b[j]) % Q
            else:
                out[idx - N] = (out[idx - N] - ai * b[j]) % Q
    return out


class TestNTT(unittest.TestCase):
    def test_constants_and_primitive_root(self) -> None:
        self.assertEqual((128 * INV_128) % Q, 1)
        self.assertEqual(pow(ZETA, 128, Q), Q - 1)
        self.assertEqual(pow(ZETA, 256, Q), 1)
        for exp in (1, 2, 4, 8, 16, 32, 64):
            self.assertNotEqual(pow(ZETA, exp, Q), 1)

    def test_ntt_roundtrip(self) -> None:
        rng = random.Random(203)
        samples = [
            [0] * N,
            [1] + [0] * (N - 1),
            [Q - 1] * N,
            [i % Q for i in range(N)],
            [rng.randrange(Q) for _ in range(N)],
            [rng.randrange(Q) for _ in range(N)],
        ]
        for poly in samples:
            self.assertEqual(ntt_inv(ntt(poly)), poly)

    def test_multiply_ntts_matches_negacyclic_convolution(self) -> None:
        rng = random.Random(768)
        for _ in range(5):
            a = [rng.randrange(Q) for _ in range(N)]
            b = [rng.randrange(Q) for _ in range(N)]
            expected = _schoolbook_negacyclic_mul(a, b)
            actual = ntt_inv(multiply_ntts(ntt(a), ntt(b)))
            self.assertEqual(actual, expected)

    def test_ntt_linearity(self) -> None:
        rng = random.Random(512)
        a = [rng.randrange(Q) for _ in range(N)]
        b = [rng.randrange(Q) for _ in range(N)]
        self.assertEqual(ntt(poly_add(a, b)), poly_add(ntt(a), ntt(b)))

    def test_base_case_multiply_matches_quadratic_mod(self) -> None:
        gamma = GAMMAS[17]
        a0, a1, b0, b1 = 1234, 2987, 412, 3100
        c0, c1 = base_case_multiply(a0, a1, b0, b1, gamma)
        self.assertEqual(c0, (a0 * b0 + a1 * b1 * gamma) % Q)
        self.assertEqual(c1, (a0 * b1 + a1 * b0) % Q)


class TestEncodingAndCompression(unittest.TestCase):
    def test_byte_encode_decode_roundtrip(self) -> None:
        rng = random.Random(1024)
        for d in (1, 4, 5, 10, 11, 12):
            modulus = Q if d == 12 else (1 << d)
            poly = [rng.randrange(modulus) for _ in range(N)]
            encoded = byte_encode(poly, d)
            self.assertEqual(len(encoded), 32 * d)
            self.assertEqual(byte_decode(encoded, d), poly)

    def test_byte_encode_rejects_out_of_range(self) -> None:
        bad_12 = [0] * N
        bad_12[5] = Q
        with self.assertRaises(ValueError):
            byte_encode(bad_12, 12)
        bad_10 = [0] * N
        bad_10[0] = 1024
        with self.assertRaises(ValueError):
            byte_encode(bad_10, 10)

    def test_byte_decode_12_reduces_mod_q(self) -> None:
        raw = bytearray(384)
        raw[0] = Q & 0xFF
        raw[1] = (Q >> 8) & 0x0F
        decoded = byte_decode(raw, 12)
        self.assertEqual(decoded[0], 0)
        self.assertFalse(check_modulus_encoding(bytes(raw), 1))

    def test_compress_decompress_exact_rounding_and_error_bound(self) -> None:
        self.assertEqual(decompress(0, 1), 0)
        self.assertEqual(decompress(1, 1), 1665)
        for d in (1, 4, 5, 10, 11, 12):
            max_err = ((Q + (1 << (d + 1))) // (1 << (d + 1))) + 1
            for x in range(Q):
                c = compress(x, d)
                self.assertTrue(0 <= c < (1 << d))
                rec = decompress(c, d)
                self.assertTrue(0 <= rec < Q)
                diff = abs(rec - x)
                dist = min(diff, Q - diff)
                self.assertLessEqual(dist, max_err)

    def test_compress_boundary_near_q(self) -> None:
        expected_q_minus_1 = {1: 0, 4: 0, 5: 0, 10: 0, 11: 2047, 12: 4095}
        for d, expected in expected_q_minus_1.items():
            self.assertEqual(compress(0, d), 0)
            self.assertEqual(compress(Q - 1, d), expected)


class TestSampling(unittest.TestCase):
    def test_sample_ntt_determinism_domain_and_range(self) -> None:
        rho = bytes(range(32))
        a = sample_ntt(rho + bytes([0, 1]))
        b = sample_ntt(rho + bytes([0, 1]))
        c = sample_ntt(rho + bytes([1, 0]))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), N)
        self.assertTrue(all(0 <= v < Q for v in a))

    def test_sample_poly_cbd_range_and_bit_order(self) -> None:
        seed = bytes(range(32, 64))
        for eta in (2, 3):
            poly = sample_poly_cbd(prf(eta, seed, 0), eta)
            self.assertEqual(len(poly), N)
            for v in poly:
                centered = v if v <= Q // 2 else v - Q
                self.assertTrue(-eta <= centered <= eta)

        crafted = bytes([0b00000011]) + bytes(127)
        poly2 = sample_poly_cbd(crafted, 2)
        self.assertEqual(poly2[0], 2)
        self.assertEqual(poly2[1], 0)

        crafted3 = bytes([0b00111000]) + bytes(191)
        poly3 = sample_poly_cbd(crafted3, 3)
        self.assertEqual(poly3[0], Q - 3)


class TestNISTACVPVectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads((VECTORS_DIR / "nist_fips203_acvp.json").read_text(encoding="utf-8"))

    def test_acvp_keygen_all_levels(self) -> None:
        self.assertEqual(len(self.data["keyGen"]), 3)
        for tc in self.data["keyGen"]:
            ek, dk = keygen_internal(
                bytes.fromhex(tc["d"]), bytes.fromhex(tc["z"]), tc["parameterSet"]
            )
            self.assertEqual(ek.hex().upper(), tc["ek"].upper())
            self.assertEqual(dk.hex().upper(), tc["dk"].upper())

    def test_acvp_encapsulation_all_levels(self) -> None:
        cases = [tc for tc in self.data["encapDecap"] if tc["function"] == "encapsulation"]
        self.assertEqual(len(cases), 3)
        for tc in cases:
            ss, ct = encaps_internal(
                bytes.fromhex(tc["ek"]), bytes.fromhex(tc["m"]), tc["parameterSet"]
            )
            self.assertEqual(ct.hex().upper(), tc["c"].upper())
            self.assertEqual(ss.hex().upper(), tc["k"].upper())

    def test_acvp_decapsulation_and_implicit_rejection_all_levels(self) -> None:
        cases = [tc for tc in self.data["encapDecap"] if tc["function"] == "decapsulation"]
        self.assertEqual(len(cases), 6)
        for tc in cases:
            ss = decaps_internal(
                bytes.fromhex(tc["dk"]), bytes.fromhex(tc["c"]), tc["parameterSet"]
            )
            self.assertEqual(ss.hex().upper(), tc["k"].upper())


class TestMLKEM(unittest.TestCase):
    def test_parameter_sizes_exact(self) -> None:
        expected = [
            (ML_KEM_512, 800, 1632, 768, 32),
            (ML_KEM_768, 1184, 2400, 1088, 32),
            (ML_KEM_1024, 1568, 3168, 1568, 32),
        ]
        for params, ek_sz, dk_sz, ct_sz, ss_sz in expected:
            self.assertEqual(params.ek_bytes, ek_sz)
            self.assertEqual(params.dk_bytes, dk_sz)
            self.assertEqual(params.ct_bytes, ct_sz)
            self.assertEqual(params.ss_bytes, ss_sz)
            ek, dk = ml_kem_keygen(params)
            ss, ct = ml_kem_encaps(ek, params)
            self.assertEqual(len(ek), ek_sz)
            self.assertEqual(len(dk), dk_sz)
            self.assertEqual(len(ct), ct_sz)
            self.assertEqual(len(ss), ss_sz)

    def test_seed_key_expand_matches_keygen_internal(self) -> None:
        seed = keygen_seed()
        self.assertEqual(len(seed), 64)
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek1, dk1 = expand_decapsulation_key(seed, params)
            ek2, dk2 = keygen_internal(seed[:32], seed[32:], params)
            self.assertEqual(ek1, ek2)
            self.assertEqual(dk1, dk2)
        with self.assertRaises(ValueError):
            expand_decapsulation_key(seed[:-1], ML_KEM_768)

    def test_kpke_roundtrip_all_levels(self) -> None:
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            d = bytes([params.param_id]) * 32
            m = bytes(range(32))
            r = bytes([0xA5]) * 32
            ek_pke, dk_pke = kpke_keygen(d, params)
            ct = kpke_encrypt(ek_pke, m, r, params)
            self.assertEqual(kpke_decrypt(dk_pke, ct, params), m)

    def test_roundtrip_ml_kem_512(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_512)
        ss_enc, ct = ml_kem_encaps(ek, ML_KEM_512)
        self.assertEqual(ss_enc, ml_kem_decaps(dk, ct, ML_KEM_512))

    def test_roundtrip_ml_kem_768(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        ss_enc, ct = ml_kem_encaps(ek, ML_KEM_768)
        self.assertEqual(ss_enc, ml_kem_decaps(dk, ct, ML_KEM_768))

    def test_roundtrip_ml_kem_1024(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_1024)
        ss_enc, ct = ml_kem_encaps(ek, ML_KEM_1024)
        self.assertEqual(ss_enc, ml_kem_decaps(dk, ct, ML_KEM_1024))

    def test_determinism_with_fixed_seeds(self) -> None:
        d = bytes(range(32))
        z = bytes(range(32, 64))
        m = bytes(range(64, 96))
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek1, dk1 = keygen_internal(d, z, params)
            ek2, dk2 = keygen_internal(d, z, params)
            self.assertEqual(ek1, ek2)
            self.assertEqual(dk1, dk2)
            ss1, ct1 = encaps_internal(ek1, m, params)
            ss2, ct2 = encaps_internal(ek2, m, params)
            self.assertEqual(ss1, ss2)
            self.assertEqual(ct1, ct2)
            self.assertEqual(decaps_internal(dk1, ct1, params), ss1)

    def test_implicit_rejection_on_single_bit_flip(self) -> None:
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            d = bytes([11 + params.param_id]) * 32
            z = bytes([77 + params.param_id]) * 32
            m = bytes([33 + params.param_id]) * 32
            ek, dk = keygen_internal(d, z, params)
            ss, ct = encaps_internal(ek, m, params)
            for idx in (0, len(ct) // 2, len(ct) - 1):
                tampered = bytearray(ct)
                tampered[idx] ^= 0x01
                tampered_bytes = bytes(tampered)
                rejected = decaps_internal(dk, tampered_bytes, params)
                self.assertEqual(len(rejected), 32)
                self.assertNotEqual(rejected, ss)
                self.assertEqual(rejected, j_hash(z + tampered_bytes))

    def test_reject_ek_with_coefficient_ge_q(self) -> None:
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek, _ = ml_kem_keygen(params)
            bad = bytearray(ek)
            bad[0] = Q & 0xFF
            bad[1] = (bad[1] & 0xF0) | ((Q >> 8) & 0x0F)
            with self.assertRaises(ValueError):
                validate_encapsulation_key(bytes(bad), params)
            with self.assertRaises(ValueError):
                ml_kem_encaps(bytes(bad), params)

    def test_reject_dk_with_bad_dk_pke_coefficient(self) -> None:
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek, dk = ml_kem_keygen(params)
            _, ct = ml_kem_encaps(ek, params)
            bad_dk = bytearray(dk)
            bad_dk[0] = Q & 0xFF
            bad_dk[1] = (bad_dk[1] & 0xF0) | ((Q >> 8) & 0x0F)
            with self.assertRaises(ValueError):
                validate_decapsulation_key(bytes(bad_dk), params)
            with self.assertRaises(ValueError):
                ml_kem_decaps(bytes(bad_dk), ct, params)

    def test_reject_dk_with_bad_ek_coefficient_even_with_valid_hash(self) -> None:
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek, dk = ml_kem_keygen(params)
            _, ct = ml_kem_encaps(ek, params)
            pke_len = params.dk_pke_bytes
            ek_end = pke_len + params.ek_bytes
            bad_dk = bytearray(dk)
            bad_dk[pke_len] = Q & 0xFF
            bad_dk[pke_len + 1] = (bad_dk[pke_len + 1] & 0xF0) | ((Q >> 8) & 0x0F)
            new_h_ek = h_hash(bytes(bad_dk[pke_len:ek_end]))
            bad_dk[ek_end : ek_end + 32] = new_h_ek
            with self.assertRaises(ValueError):
                validate_decapsulation_key(bytes(bad_dk), params)
            with self.assertRaises(ValueError):
                ml_kem_decaps(bytes(bad_dk), ct, params)

    def test_reject_invalid_dk_and_wrong_lengths(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        _, ct = ml_kem_encaps(ek, ML_KEM_768)
        bad_dk = bytearray(dk)
        bad_dk[ML_KEM_768.dk_pke_bytes + ML_KEM_768.ek_bytes] ^= 0xFF
        with self.assertRaises(ValueError):
            ml_kem_decaps(bytes(bad_dk), ct, ML_KEM_768)
        with self.assertRaises(ValueError):
            ml_kem_encaps(ek[:-1], ML_KEM_768)
        with self.assertRaises(ValueError):
            ml_kem_decaps(dk, ct[:-1], ML_KEM_768)


class TestX25519(unittest.TestCase):
    def test_rfc7748_section_5_2_vectors(self) -> None:
        k1 = bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")
        u1 = bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
        self.assertEqual(
            x25519(k1, u1).hex(),
            "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552",
        )
        k2 = bytes.fromhex("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d")
        u2 = bytes.fromhex("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493")
        self.assertEqual(
            x25519(k2, u2).hex(),
            "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957",
        )

    def test_rfc7748_section_5_2_iterated(self) -> None:
        k = bytes.fromhex("09" + "00" * 31)
        u = k
        for i in range(1, 1001):
            res = x25519(k, u)
            u = k
            k = res
            if i == 1:
                self.assertEqual(
                    k.hex(),
                    "422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079",
                )
            if i == 1000:
                self.assertEqual(
                    k.hex(),
                    "684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51",
                )

    def test_rfc7748_section_6_1_exchange(self) -> None:
        a_sk = bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
        b_sk = bytes.fromhex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
        a_pk = x25519_base(a_sk)
        b_pk = x25519_base(b_sk)
        self.assertEqual(
            a_pk.hex(), "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
        )
        self.assertEqual(
            b_pk.hex(), "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
        )
        ss_a = x25519_shared(a_sk, b_pk)
        ss_b = x25519_shared(b_sk, a_pk)
        self.assertEqual(ss_a, ss_b)
        self.assertEqual(
            ss_a.hex(), "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
        )

    def test_x25519_clamping_and_low_order_rejection(self) -> None:
        raw = bytes([0xFF] * 32)
        clamped = clamp_scalar(raw)
        self.assertEqual(clamped[0] & 0x07, 0)
        self.assertEqual(clamped[31] & 0xC0, 0x40)
        sk = bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
        for pt in LOW_ORDER_POINTS:
            self.assertEqual(x25519(sk, pt), bytes(32))
            with self.assertRaises(ValueError):
                x25519_shared(sk, pt)


class TestXWing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vectors = json.loads(
            (VECTORS_DIR / "xwing_cfrg_vectors.json").read_text(encoding="utf-8")
        )

    def test_official_cfrg_vectors(self) -> None:
        self.assertEqual(len(self.vectors), 3)
        for tc in self.vectors:
            seed = bytes.fromhex(tc["seed"])
            eseed = bytes.fromhex(tc["eseed"])
            exp_pk = bytes.fromhex(tc["pk"])
            exp_ct = bytes.fromhex(tc["ct"])
            exp_ss = bytes.fromhex(tc["ss"])
            pk, sk = xwing_keygen_derand(seed)
            self.assertEqual(pk, exp_pk)
            ss, ct = xwing_encaps_derand(pk, eseed)
            self.assertEqual(ct, exp_ct)
            self.assertEqual(ss, exp_ss)
            self.assertEqual(xwing_decaps(sk, ct), exp_ss)
            self.assertEqual(xwing_decaps(seed, ct), exp_ss)

    def test_xwing_sizes_and_roundtrip(self) -> None:
        pk, sk = xwing_keygen()
        self.assertEqual(len(pk), XWING_PK_BYTES)
        self.assertEqual(len(sk), XWING_SK_BYTES)
        ss_enc, ct = xwing_encaps(pk)
        self.assertEqual(len(ct), XWING_CT_BYTES)
        self.assertEqual(len(ss_enc), XWING_SS_BYTES)
        self.assertEqual(xwing_decaps(sk, ct), ss_enc)

    def test_xwing_implicit_rejection_and_ct_tampering(self) -> None:
        pk, sk = xwing_keygen()
        ss, ct = xwing_encaps(pk)
        bad_m = bytearray(ct)
        bad_m[0] ^= 0x01
        rej_m = xwing_decaps(sk, bytes(bad_m))
        self.assertEqual(len(rej_m), 32)
        self.assertNotEqual(rej_m, ss)

        bad_x = bytearray(ct)
        bad_x[-1] ^= 0x01
        rej_x = xwing_decaps(sk, bytes(bad_x))
        self.assertEqual(len(rej_x), 32)
        self.assertNotEqual(rej_x, ss)

    def test_xwing_combiner_label_and_validation(self) -> None:
        self.assertEqual(XWING_LABEL, b"\x5c\x2e\x2f\x2f\x5e\x5c")
        s1 = bytes([1]) * 32
        s2 = bytes([2]) * 32
        c = bytes([3]) * 32
        p = bytes([4]) * 32
        self.assertEqual(len(xwing_combiner(s1, s2, c, p)), 32)
        self.assertNotEqual(xwing_combiner(s1, s2, c, p), xwing_combiner(s2, s1, c, p))
        with self.assertRaises(ValueError):
            xwing_combiner(s1[:-1], s2, c, p)
        with self.assertRaises(ValueError):
            xwing_decaps(bytes(XWING_SK_SEED_BYTES - 1), bytes(XWING_CT_BYTES))


class TestVaultAndCLI(unittest.TestCase):
    def test_vault_v2_seal_open_various_payloads_and_xwing(self) -> None:
        payloads = [
            b"",
            b"\x00\xff\x01\xfeML-KEM payload\x00",
            os.urandom(140000),
        ]
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek, dk = ml_kem_keygen(params)
            for data in payloads:
                sealed = seal_bytes(data, ek, params, aad=b"v2-meta")
                self.assertEqual(open_bytes(sealed, dk, aad=b"v2-meta"), data)
        pk, sk = xwing_keygen()
        data = os.urandom(70000)
        sealed = seal_bytes(data, pk, aad=b"xwing-aad")
        info = inspect_bytes(sealed)
        self.assertEqual(info["format"], "MLKMV2")
        self.assertEqual(info["algorithm"], "X-Wing")
        self.assertEqual(open_bytes(sealed, sk, aad=b"xwing-aad"), data)

    def test_vault_v2_multi_recipient_3_open_4th_fails(self) -> None:
        ek1, dk1 = ml_kem_keygen(ML_KEM_512)
        ek2, dk2 = ml_kem_keygen(ML_KEM_768)
        pk3, sk3 = xwing_keygen()
        _, dk4 = ml_kem_keygen(ML_KEM_768)
        payload = os.urandom(10000)
        aad = b"group-doc-42"
        sealed = seal_bytes_multi(payload, [ek1, ek2, pk3], aad=aad)
        info = inspect_bytes(sealed)
        self.assertEqual(info["format"], "MLKMV2")
        self.assertEqual(info["recipient_count"], 3)
        self.assertEqual(info["algorithm"], "MULTI")
        self.assertEqual(open_bytes(sealed, dk1, aad=aad), payload)
        self.assertEqual(open_bytes(sealed, dk2, aad=aad), payload)
        self.assertEqual(open_bytes(sealed, sk3, aad=aad), payload)
        with self.assertRaises(ValueError):
            open_bytes(sealed, dk4, aad=aad)

    def test_vault_v2_rejects_aad_tampering_and_recipient_commit_tampering(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        sealed = seal_bytes(b"secret record", ek, ML_KEM_768, aad=b"alpha")
        with self.assertRaises(ValueError):
            open_bytes(sealed, dk, aad=b"alphb")
        with self.assertRaises(ValueError):
            open_bytes(sealed, dk, aad=b"alpha-longer")
        with self.assertRaises(ValueError):
            open_bytes(sealed, dk)

        tampered = bytearray(sealed)
        commit_pos = HEADER_V2.size + RECIPIENT_HDR.size + ML_KEM_768.ct_bytes + DEK_BYTES
        tampered[commit_pos] ^= 0x01
        with self.assertRaises(ValueError):
            open_bytes(bytes(tampered), dk, aad=b"alpha")

    def test_vault_v2_rejects_truncated_reordered_and_trailing_chunks(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        payload = os.urandom(2500)
        sealed = seal_bytes(payload, ek, ML_KEM_768, chunk_size=1024)
        rec_end = HEADER_V2.size + RECIPIENT_HDR.size + ML_KEM_768.ct_bytes + DEK_BYTES + TAG_BYTES

        chunks: list[bytes] = []
        pos = rec_end
        while pos < len(sealed):
            _, _, clen = CHUNK_HDR.unpack_from(sealed, pos)
            end = pos + CHUNK_HDR.size + clen + TAG_BYTES
            chunks.append(sealed[pos:end])
            pos = end
        self.assertEqual(len(chunks), 3)

        truncated = sealed[: rec_end + len(chunks[0])]
        with self.assertRaises(ValueError):
            open_bytes(truncated, dk)

        reordered = sealed[:rec_end] + chunks[1] + chunks[0] + chunks[2]
        with self.assertRaises(ValueError):
            open_bytes(reordered, dk)

        trailing = sealed + b"\x00"
        with self.assertRaises(ValueError):
            open_bytes(trailing, dk)

    def test_vault_v1_backward_compatibility(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        payload = b"legacy MLKMV1 payload" * 10
        v1_blob = seal_v1_bytes(payload, ek, ML_KEM_768)
        info = inspect_bytes(v1_blob)
        self.assertEqual(info["format"], "MLKMV1")
        self.assertEqual(info["algorithm"], "ML-KEM-768")
        self.assertEqual(open_bytes(v1_blob, dk), payload)
        with self.assertRaises(ValueError):
            open_bytes(v1_blob, dk, aad=b"unsupported")

    def test_cli_end_to_end_and_hardening(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            alice = tmp_path / "alice"
            bob = tmp_path / "bob"
            seed_path = tmp_path / "alice.seed"
            src = tmp_path / "input.bin"
            sealed = tmp_path / "input.vault"
            restored = tmp_path / "output.bin"
            ct_path = tmp_path / "shared.ct"
            ss1_path = tmp_path / "ss1.bin"
            ss2_path = tmp_path / "ss2.bin"
            src.write_bytes(os.urandom(70000))

            ss1_path.write_bytes(b"preexisting")
            os.chmod(ss1_path, 0o644)

            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    [
                        "keygen",
                        "--alg",
                        "ML-KEM-768",
                        "--out-prefix",
                        str(alice),
                        "--seed",
                        str(seed_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(stat.S_IMODE(Path(f"{alice}.dk").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(seed_path.stat().st_mode), 0o600)
            self.assertEqual(seed_path.stat().st_size, 64)

            with redirect_stdout(io.StringIO()):
                rc = cli.main(["keygen", "--alg", "X-Wing", "--out-prefix", str(bob)])
            self.assertEqual(rc, 0)
            self.assertEqual(stat.S_IMODE(Path(f"{bob}.dk").stat().st_mode), 0o600)

            enc_out = io.StringIO()
            with redirect_stdout(enc_out):
                rc = cli.main(
                    ["encaps", "--ek", f"{alice}.ek", "--ct", str(ct_path), "--ss", str(ss1_path)]
                )
            self.assertEqual(rc, 0)
            self.assertNotIn("ss=", enc_out.getvalue())
            self.assertEqual(stat.S_IMODE(ss1_path.stat().st_mode), 0o600)

            dec_out = io.StringIO()
            with redirect_stdout(dec_out):
                rc = cli.main(
                    ["decaps", "--dk", f"{alice}.dk", "--ct", str(ct_path), "--ss", str(ss2_path)]
                )
            self.assertEqual(rc, 0)
            self.assertNotIn("ss=", dec_out.getvalue())
            self.assertEqual(ss1_path.read_bytes(), ss2_path.read_bytes())

            show_out = io.StringIO()
            with redirect_stdout(show_out):
                rc = cli.main(
                    [
                        "decaps",
                        "--dk",
                        f"{alice}.dk",
                        "--ct",
                        str(ct_path),
                        "--ss",
                        str(ss2_path),
                        "--show-secret",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn(ss1_path.read_bytes().hex(), show_out.getvalue())

            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    [
                        "seal",
                        "--ek",
                        f"{alice}.ek",
                        "--ek",
                        f"{bob}.ek",
                        "--aad",
                        "cli-aad",
                        "--in",
                        str(src),
                        "--out",
                        str(sealed),
                    ]
                )
            self.assertEqual(rc, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["inspect", "--in", str(sealed), "--json"])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertEqual(info["format"], "MLKMV2")
            self.assertEqual(info["recipient_count"], 2)

            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    [
                        "open",
                        "--dk",
                        f"{bob}.dk",
                        "--aad",
                        "cli-aad",
                        "--in",
                        str(sealed),
                        "--out",
                        str(restored),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(restored.read_bytes(), src.read_bytes())

            with redirect_stdout(io.StringIO()):
                rc = cli.main(["bench", "--alg", "X-Wing", "--iters", "2"])
            self.assertEqual(rc, 0)

    def test_cli_audit_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["audit", "--rounds", "15", "--json"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["ok"])
        self.assertEqual(report["fips203_kat"]["passed"], 12)
        self.assertEqual(report["rfc7748"]["passed"], 12)
        self.assertEqual(report["xwing_kat"]["passed"], 3)
        self.assertTrue(report["cbd"]["ok"])
        self.assertIn("t_stat", report["timing"])

    def test_audit_api_direct(self) -> None:
        report = run_audit(timing_rounds=10)
        self.assertTrue(report["ok"])


if __name__ == "__main__":
    unittest.main()
