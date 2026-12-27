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
    keygen_internal,
    ml_kem_decaps,
    ml_kem_encaps,
    ml_kem_keygen,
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
from mlkem.sampling import j_hash, prf, sample_ntt, sample_poly_cbd
from mlkem.vault import inspect_bytes, open_bytes, seal_bytes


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
        ss_dec = ml_kem_decaps(dk, ct, ML_KEM_512)
        self.assertEqual(ss_enc, ss_dec)

    def test_roundtrip_ml_kem_768(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        ss_enc, ct = ml_kem_encaps(ek, ML_KEM_768)
        ss_dec = ml_kem_decaps(dk, ct, ML_KEM_768)
        self.assertEqual(ss_enc, ss_dec)

    def test_roundtrip_ml_kem_1024(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_1024)
        ss_enc, ct = ml_kem_encaps(ek, ML_KEM_1024)
        ss_dec = ml_kem_decaps(dk, ct, ML_KEM_1024)
        self.assertEqual(ss_enc, ss_dec)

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
            # 12-bit value 3329 = 0x0D01 in little-endian packing
            bad[0] = Q & 0xFF
            bad[1] = (bad[1] & 0xF0) | ((Q >> 8) & 0x0F)
            with self.assertRaises(ValueError):
                validate_encapsulation_key(bytes(bad), params)
            with self.assertRaises(ValueError):
                ml_kem_encaps(bytes(bad), params)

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


class TestVaultAndCLI(unittest.TestCase):
    def test_vault_seal_open_various_payloads(self) -> None:
        payloads = [
            b"",
            b"\x00\xff\x01\xfeML-KEM payload\x00",
            os.urandom(12500),
        ]
        for params in (ML_KEM_512, ML_KEM_768, ML_KEM_1024):
            ek, dk = ml_kem_keygen(params)
            for data in payloads:
                sealed = seal_bytes(data, ek, params)
                self.assertEqual(open_bytes(sealed, dk), data)

    def test_vault_detects_tampering_anywhere(self) -> None:
        ek, dk = ml_kem_keygen(ML_KEM_768)
        data = b"confidential binary record" * 8
        sealed = seal_bytes(data, ek, ML_KEM_768)
        info = inspect_bytes(sealed)
        positions = [
            info["header_bytes"],
            info["header_bytes"] + 17,
            info["header_bytes"] + info["ct_bytes"] + 5,
            len(sealed) - 1,
        ]
        for pos in positions:
            tampered = bytearray(sealed)
            tampered[pos] ^= 0x01
            with self.assertRaises(ValueError):
                open_bytes(bytes(tampered), dk)

    def test_vault_inspect_metadata(self) -> None:
        ek, _ = ml_kem_keygen(ML_KEM_1024)
        payload = b"metadata check"
        sealed = seal_bytes(payload, ek, ML_KEM_1024)
        info = inspect_bytes(sealed)
        self.assertEqual(info["format"], "MLKMV1")
        self.assertEqual(info["algorithm"], "ML-KEM-1024")
        self.assertEqual(info["ct_bytes"], ML_KEM_1024.ct_bytes)
        self.assertEqual(info["payload_bytes"], len(payload))
        self.assertEqual(info["total_bytes"], len(sealed))

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prefix = tmp_path / "alice"
            src = tmp_path / "input.bin"
            sealed = tmp_path / "input.vault"
            restored = tmp_path / "output.bin"
            ct_path = tmp_path / "shared.ct"
            ss1_path = tmp_path / "ss1.bin"
            ss2_path = tmp_path / "ss2.bin"
            src.write_bytes(os.urandom(5000))

            with redirect_stdout(io.StringIO()):
                rc = cli.main(["keygen", "--alg", "ML-KEM-768", "--out-prefix", str(prefix)])
            self.assertEqual(rc, 0)
            dk_mode = stat.S_IMODE(Path(f"{prefix}.dk").stat().st_mode)
            self.assertEqual(dk_mode, 0o600)

            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    ["encaps", "--ek", f"{prefix}.ek", "--ct", str(ct_path), "--ss", str(ss1_path)]
                )
            self.assertEqual(rc, 0)
            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    ["decaps", "--dk", f"{prefix}.dk", "--ct", str(ct_path), "--ss", str(ss2_path)]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(ss1_path.read_bytes(), ss2_path.read_bytes())

            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    ["seal", "--ek", f"{prefix}.ek", "--in", str(src), "--out", str(sealed)]
                )
            self.assertEqual(rc, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["inspect", "--in", str(sealed), "--json"])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertEqual(info["algorithm"], "ML-KEM-768")

            with redirect_stdout(io.StringIO()):
                rc = cli.main(
                    ["open", "--dk", f"{prefix}.dk", "--in", str(sealed), "--out", str(restored)]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(restored.read_bytes(), src.read_bytes())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["bench", "--alg", "ML-KEM-512", "--iters", "2"])
            self.assertEqual(rc, 0)
            self.assertIn("ML-KEM-512", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
