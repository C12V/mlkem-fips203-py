import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

from .audit import run_audit
from .kem import (
    expand_decapsulation_key,
    keygen_seed,
    ml_kem_decaps,
    ml_kem_encaps,
    ml_kem_keygen,
)
from .params import (
    PARAM_BY_DK_SIZE,
    PARAM_BY_EK_SIZE,
    PARAM_SETS,
    resolve_params,
)
from .vault import DEFAULT_CHUNK_SIZE, inspect_file, open_file, seal_file_multi
from .xwing import (
    XWING_NAME,
    XWING_PK_BYTES,
    XWING_SK_BYTES,
    XWING_SK_SEED_BYTES,
    xwing_decaps,
    xwing_encaps,
    xwing_keygen_derand,
)

ALL_ALGS = [*PARAM_SETS.keys(), XWING_NAME]


def _infer_ek_alg(ek: bytes, alg: str | None) -> str:
    if alg is not None:
        if alg == XWING_NAME:
            return XWING_NAME
        return resolve_params(alg).name
    if len(ek) == XWING_PK_BYTES:
        return XWING_NAME
    if len(ek) in PARAM_BY_EK_SIZE:
        return PARAM_BY_EK_SIZE[len(ek)].name
    raise ValueError(f"cannot infer algorithm from {len(ek)}-byte encapsulation key")


def _infer_dk_alg(dk: bytes, alg: str | None) -> str:
    if alg is not None:
        if alg == XWING_NAME:
            return XWING_NAME
        return resolve_params(alg).name
    if len(dk) in (XWING_SK_BYTES, XWING_SK_SEED_BYTES):
        return XWING_NAME
    if len(dk) in PARAM_BY_DK_SIZE:
        return PARAM_BY_DK_SIZE[len(dk)].name
    raise ValueError(f"cannot infer algorithm from {len(dk)}-byte decapsulation key")


def _write_secret_file(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as fp:
        if hasattr(os, "fchmod"):
            os.fchmod(fp.fileno(), 0o600)
        fp.write(data)


def _read_aad(args: argparse.Namespace) -> bytes:
    if args.aad and args.aad_file:
        raise ValueError("use either --aad or --aad-file, not both")
    if args.aad_file:
        return Path(args.aad_file).read_bytes()
    if args.aad:
        return args.aad.encode("utf-8")
    return b""


def _cmd_keygen(args: argparse.Namespace) -> int:
    alg = args.alg
    if alg == XWING_NAME:
        seed = secrets.token_bytes(XWING_SK_SEED_BYTES)
        ek, dk = xwing_keygen_derand(seed)
    else:
        params = resolve_params(alg)
        seed = keygen_seed()
        ek, dk = expand_decapsulation_key(seed, params)
    if args.out_prefix:
        ek_path = Path(f"{args.out_prefix}.ek")
        dk_path = Path(f"{args.out_prefix}.dk")
        seed_path = Path(args.seed) if args.seed else None
    else:
        ek_path = Path(args.ek)
        dk_path = Path(args.dk)
        seed_path = Path(args.seed) if args.seed else None
    ek_path.write_bytes(ek)
    _write_secret_file(dk_path, dk)
    if seed_path is not None:
        _write_secret_file(seed_path, seed)
        print(
            f"{alg}: ek={ek_path} ({len(ek)}B), dk={dk_path} ({len(dk)}B), seed={seed_path} ({len(seed)}B)"
        )
    else:
        print(f"{alg}: ek={ek_path} ({len(ek)}B), dk={dk_path} ({len(dk)}B)")
    return 0


def _cmd_encaps(args: argparse.Namespace) -> int:
    ek = Path(args.ek).read_bytes()
    alg = _infer_ek_alg(ek, args.alg)
    if alg == XWING_NAME:
        ss, ct = xwing_encaps(ek)
    else:
        ss, ct = ml_kem_encaps(ek, alg)
    if args.ct:
        Path(args.ct).write_bytes(ct)
    if args.ss:
        _write_secret_file(Path(args.ss), ss)
    if args.show_secret or not args.ss:
        print(f"{alg}: ct={len(ct)}B ss={ss.hex()}")
    else:
        print(f"{alg}: ct={len(ct)}B ss_file={args.ss}")
    return 0


def _cmd_decaps(args: argparse.Namespace) -> int:
    dk = Path(args.dk).read_bytes()
    ct = Path(args.ct).read_bytes()
    alg = _infer_dk_alg(dk, args.alg)
    if alg == XWING_NAME:
        ss = xwing_decaps(dk, ct)
    else:
        ss = ml_kem_decaps(dk, ct, alg)
    if args.ss:
        _write_secret_file(Path(args.ss), ss)
    if args.show_secret or not args.ss:
        print(f"{alg}: ss={ss.hex()}")
    else:
        print(f"{alg}: ss_file={args.ss}")
    return 0


def _cmd_seal(args: argparse.Namespace) -> int:
    aad = _read_aad(args)
    if args.alg is not None and len(args.ek) != 1:
        raise ValueError("--alg can only be specified with a single --ek")
    recipients: list[tuple[bytes, str | None]] = []
    algs: list[str] = []
    for ek_file in args.ek:
        ek = Path(ek_file).read_bytes()
        alg = _infer_ek_alg(ek, args.alg)
        recipients.append((ek, alg))
        algs.append(alg)
    seal_file_multi(
        args.input,
        args.output,
        recipients,
        aad=aad,
        chunk_size=args.chunk_size,
    )
    out_size = Path(args.output).stat().st_size
    label = algs[0] if len(algs) == 1 else f"{len(algs)} recipients"
    print(f"sealed {args.input} -> {args.output} ({label}, {out_size}B)")
    return 0


def _cmd_open(args: argparse.Namespace) -> int:
    aad = _read_aad(args)
    dk = Path(args.dk).read_bytes()
    open_file(args.input, args.output, dk, aad=aad)
    out_size = Path(args.output).stat().st_size
    print(f"opened {args.input} -> {args.output} ({out_size}B)")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_file(args.input)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for key, value in info.items():
            print(f"{key}: {value}")
    return 0


def run_benchmark(alg: str = "ALL", iters: int = 20) -> list[dict[str, float | str]]:
    if iters < 1:
        raise ValueError("iters must be >= 1")
    targets = ALL_ALGS if alg == "ALL" else [alg]
    results: list[dict[str, float | str]] = []
    for name in targets:
        if name == XWING_NAME:
            seed = secrets.token_bytes(XWING_SK_SEED_BYTES)
            ek, dk = xwing_keygen_derand(seed)
            _, ct = xwing_encaps(ek)

            t0 = time.perf_counter()
            for _ in range(iters):
                xwing_keygen_derand(seed)
            t_keygen = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                xwing_encaps(ek)
            t_encaps = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                xwing_decaps(dk, ct)
            t_decaps = (time.perf_counter() - t0) / iters
        else:
            params = resolve_params(name)
            ek, dk = ml_kem_keygen(params)
            _, ct = ml_kem_encaps(ek, params)

            t0 = time.perf_counter()
            for _ in range(iters):
                ml_kem_keygen(params)
            t_keygen = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                ml_kem_encaps(ek, params)
            t_encaps = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                ml_kem_decaps(dk, ct, params)
            t_decaps = (time.perf_counter() - t0) / iters

        results.append(
            {
                "algorithm": name,
                "iters": iters,
                "keygen_ms": t_keygen * 1000.0,
                "encaps_ms": t_encaps * 1000.0,
                "decaps_ms": t_decaps * 1000.0,
                "keygen_ops_s": 1.0 / t_keygen,
                "encaps_ops_s": 1.0 / t_encaps,
                "decaps_ops_s": 1.0 / t_decaps,
            }
        )
    return results


def _cmd_bench(args: argparse.Namespace) -> int:
    rows = run_benchmark(args.alg, args.iters)
    print(f"{'Algorithm':<12} {'KeyGen (ms)':>12} {'Encaps (ms)':>12} {'Decaps (ms)':>12} {'KeyGen/s':>10}")
    for row in rows:
        print(
            f"{row['algorithm']:<12} {row['keygen_ms']:>12.2f} {row['encaps_ms']:>12.2f} "
            f"{row['decaps_ms']:>12.2f} {row['keygen_ops_s']:>10.1f}"
        )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    report = run_audit(timing_rounds=args.rounds)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key in ("fips203_kat", "rfc7748", "xwing_kat"):
            item = report[key]
            status = "PASS" if item["ok"] else "FAIL"
            print(f"[{status}] {item['name']}: {item['passed']}/{item['total']}")
        cbd = report["cbd"]
        cbd_status = "PASS" if cbd["ok"] else "FAIL"
        print(
            f"[{cbd_status}] {cbd['name']}: "
            f"eta2={cbd['details']['eta_2_chi2']} (<= {cbd['limits']['eta_2']}), "
            f"eta3={cbd['details']['eta_3_chi2']} (<= {cbd['limits']['eta_3']})"
        )
        t = report["timing"]
        t_status = "PASS" if t["within_threshold"] else "WARN"
        print(
            f"[{t_status}] {t['name']}: "
            f"valid={t['valid_mean_ms']}ms tampered={t['tampered_mean_ms']}ms "
            f"t={t['t_stat']} (rounds={t['rounds']})"
        )
        print(f"note: {t['note']}")
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlkem",
        description="NIST FIPS 203 ML-KEM, X-Wing hybrid KEM and MLKMV2 file vault",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_keygen = sub.add_parser("keygen", help="generate ML-KEM or X-Wing key pair")
    p_keygen.add_argument("--alg", choices=ALL_ALGS, default="ML-KEM-768")
    p_keygen.add_argument("--out-prefix", help="output prefix for .ek and .dk files")
    p_keygen.add_argument("--ek", default="key.ek", help="encapsulation key output path")
    p_keygen.add_argument("--dk", default="key.dk", help="decapsulation key output path")
    p_keygen.add_argument("--seed", help="optional output path for secret seed")
    p_keygen.set_defaults(func=_cmd_keygen)

    p_encaps = sub.add_parser("encaps", help="encapsulate shared secret")
    p_encaps.add_argument("--ek", required=True)
    p_encaps.add_argument("--alg", choices=ALL_ALGS)
    p_encaps.add_argument("--ct", help="ciphertext output path")
    p_encaps.add_argument("--ss", help="shared secret output path")
    p_encaps.add_argument("--show-secret", action="store_true", help="print ss hex to stdout")
    p_encaps.set_defaults(func=_cmd_encaps)

    p_decaps = sub.add_parser("decaps", help="decapsulate shared secret")
    p_decaps.add_argument("--dk", required=True)
    p_decaps.add_argument("--ct", required=True)
    p_decaps.add_argument("--alg", choices=ALL_ALGS)
    p_decaps.add_argument("--ss", help="shared secret output path")
    p_decaps.add_argument("--show-secret", action="store_true", help="print ss hex to stdout")
    p_decaps.set_defaults(func=_cmd_decaps)

    p_seal = sub.add_parser("seal", help="encrypt and authenticate a file (MLKMV2)")
    p_seal.add_argument("--ek", action="append", required=True, help="recipient public key (repeatable)")
    p_seal.add_argument("--in", dest="input", required=True)
    p_seal.add_argument("--out", dest="output", required=True)
    p_seal.add_argument("--alg", choices=ALL_ALGS)
    p_seal.add_argument("--aad", help="associated authenticated data (UTF-8)")
    p_seal.add_argument("--aad-file", help="file containing associated authenticated data")
    p_seal.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p_seal.set_defaults(func=_cmd_seal)

    p_open = sub.add_parser("open", help="verify and decrypt a vault file (MLKMV1/MLKMV2)")
    p_open.add_argument("--dk", required=True)
    p_open.add_argument("--in", dest="input", required=True)
    p_open.add_argument("--out", dest="output", required=True)
    p_open.add_argument("--aad", help="associated authenticated data (UTF-8)")
    p_open.add_argument("--aad-file", help="file containing associated authenticated data")
    p_open.set_defaults(func=_cmd_open)

    p_inspect = sub.add_parser("inspect", help="show vault header metadata")
    p_inspect.add_argument("--in", dest="input", required=True)
    p_inspect.add_argument("--json", action="store_true")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_bench = sub.add_parser("bench", help="benchmark keygen, encaps and decaps")
    p_bench.add_argument("--alg", choices=["ALL", *ALL_ALGS], default="ALL")
    p_bench.add_argument("--iters", type=int, default=20)
    p_bench.set_defaults(func=_cmd_bench)

    p_audit = sub.add_parser("audit", help="run KAT, statistical and timing self-checks")
    p_audit.add_argument("--rounds", type=int, default=60)
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=_cmd_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
