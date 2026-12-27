import argparse
import json
import os
import sys
import time
from pathlib import Path

from .kem import ml_kem_decaps, ml_kem_encaps, ml_kem_keygen
from .params import (
    MLKEMParams,
    PARAM_BY_DK_SIZE,
    PARAM_BY_EK_SIZE,
    PARAM_SETS,
    resolve_params,
)
from .vault import inspect_file, open_file, seal_file


def _infer_ek_params(ek: bytes, alg: str | None) -> MLKEMParams:
    if alg is not None:
        return resolve_params(alg)
    if len(ek) in PARAM_BY_EK_SIZE:
        return PARAM_BY_EK_SIZE[len(ek)]
    raise ValueError(f"cannot infer parameter set from {len(ek)}-byte encapsulation key")


def _infer_dk_params(dk: bytes, alg: str | None) -> MLKEMParams:
    if alg is not None:
        return resolve_params(alg)
    if len(dk) in PARAM_BY_DK_SIZE:
        return PARAM_BY_DK_SIZE[len(dk)]
    raise ValueError(f"cannot infer parameter set from {len(dk)}-byte decapsulation key")


def _write_secret_file(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _cmd_keygen(args: argparse.Namespace) -> int:
    params = resolve_params(args.alg)
    ek, dk = ml_kem_keygen(params)
    if args.out_prefix:
        ek_path = Path(f"{args.out_prefix}.ek")
        dk_path = Path(f"{args.out_prefix}.dk")
    else:
        ek_path = Path(args.ek)
        dk_path = Path(args.dk)
    ek_path.write_bytes(ek)
    _write_secret_file(dk_path, dk)
    print(f"{params.name}: ek={ek_path} ({len(ek)}B), dk={dk_path} ({len(dk)}B)")
    return 0


def _cmd_encaps(args: argparse.Namespace) -> int:
    ek = Path(args.ek).read_bytes()
    params = _infer_ek_params(ek, args.alg)
    ss, ct = ml_kem_encaps(ek, params)
    if args.ct:
        Path(args.ct).write_bytes(ct)
    if args.ss:
        _write_secret_file(Path(args.ss), ss)
    print(f"{params.name}: ct={len(ct)}B ss={ss.hex()}")
    return 0


def _cmd_decaps(args: argparse.Namespace) -> int:
    dk = Path(args.dk).read_bytes()
    ct = Path(args.ct).read_bytes()
    params = _infer_dk_params(dk, args.alg)
    ss = ml_kem_decaps(dk, ct, params)
    if args.ss:
        _write_secret_file(Path(args.ss), ss)
    print(f"{params.name}: ss={ss.hex()}")
    return 0


def _cmd_seal(args: argparse.Namespace) -> int:
    ek = Path(args.ek).read_bytes()
    params = _infer_ek_params(ek, args.alg)
    seal_file(args.input, args.output, ek, params)
    out_size = Path(args.output).stat().st_size
    print(f"sealed {args.input} -> {args.output} ({params.name}, {out_size}B)")
    return 0


def _cmd_open(args: argparse.Namespace) -> int:
    dk = Path(args.dk).read_bytes()
    open_file(args.input, args.output, dk)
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
    targets = list(PARAM_SETS.values()) if alg == "ALL" else [resolve_params(alg)]
    results: list[dict[str, float | str]] = []
    for params in targets:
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
                "algorithm": params.name,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlkem", description="NIST FIPS 203 ML-KEM CLI and file vault")
    sub = parser.add_subparsers(dest="command", required=True)
    alg_choices = list(PARAM_SETS.keys())

    p_keygen = sub.add_parser("keygen", help="generate ML-KEM key pair")
    p_keygen.add_argument("--alg", choices=alg_choices, default="ML-KEM-768")
    p_keygen.add_argument("--out-prefix", help="output prefix for .ek and .dk files")
    p_keygen.add_argument("--ek", default="key.ek", help="encapsulation key output path")
    p_keygen.add_argument("--dk", default="key.dk", help="decapsulation key output path")
    p_keygen.set_defaults(func=_cmd_keygen)

    p_encaps = sub.add_parser("encaps", help="encapsulate shared secret")
    p_encaps.add_argument("--ek", required=True)
    p_encaps.add_argument("--alg", choices=alg_choices)
    p_encaps.add_argument("--ct", help="ciphertext output path")
    p_encaps.add_argument("--ss", help="shared secret output path")
    p_encaps.set_defaults(func=_cmd_encaps)

    p_decaps = sub.add_parser("decaps", help="decapsulate shared secret")
    p_decaps.add_argument("--dk", required=True)
    p_decaps.add_argument("--ct", required=True)
    p_decaps.add_argument("--alg", choices=alg_choices)
    p_decaps.add_argument("--ss", help="shared secret output path")
    p_decaps.set_defaults(func=_cmd_decaps)

    p_seal = sub.add_parser("seal", help="encrypt and authenticate a file")
    p_seal.add_argument("--ek", required=True)
    p_seal.add_argument("--in", dest="input", required=True)
    p_seal.add_argument("--out", dest="output", required=True)
    p_seal.add_argument("--alg", choices=alg_choices)
    p_seal.set_defaults(func=_cmd_seal)

    p_open = sub.add_parser("open", help="verify and decrypt a vault file")
    p_open.add_argument("--dk", required=True)
    p_open.add_argument("--in", dest="input", required=True)
    p_open.add_argument("--out", dest="output", required=True)
    p_open.set_defaults(func=_cmd_open)

    p_inspect = sub.add_parser("inspect", help="show vault header metadata")
    p_inspect.add_argument("--in", dest="input", required=True)
    p_inspect.add_argument("--json", action="store_true")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_bench = sub.add_parser("bench", help="benchmark keygen, encaps and decaps")
    p_bench.add_argument("--alg", choices=["ALL", *alg_choices], default="ALL")
    p_bench.add_argument("--iters", type=int, default=20)
    p_bench.set_defaults(func=_cmd_bench)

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
