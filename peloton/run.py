"""One-command CLI runner for Peloton: ingest, train, serve, test, colab-zip, bench."""
from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))


def cmd_ingest(args: argparse.Namespace) -> None:
    from pipeline.ingest import ingest_external_cycling_file, ingest_simulated_peloton
    res = ingest_external_cycling_file(Path(args.file), chunk_size=args.chunk_size) if args.file else ingest_simulated_peloton(seed=args.seed, n_riders=args.riders)
    print(f"[ingest] completed: {res}")


def cmd_train(args: argparse.Namespace) -> None:
    from peloton_ml.train_all import run_full_peloton_training
    res = run_full_peloton_training(seed=args.seed)
    print(f"[train] completed: version={res['version']}, models={list(res['metrics'].keys())}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    uvicorn.run("backend.main:app", host=args.host, port=args.port, reload=args.reload)


def cmd_test(_args: argparse.Namespace) -> None:
    suite = unittest.TestLoader().discover(str(ROOT / "tests"), pattern="test_*.py")
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)


def cmd_colab_zip(_args: argparse.Namespace) -> None:
    from colab.make_colab_zip import build_colab_zip
    print(f"[colab-zip] built {build_colab_zip()}")


def cmd_bench(args: argparse.Namespace) -> None:
    from pipeline.bench_5m import run_5m_timing_benchmark
    print(f"[bench] {run_5m_timing_benchmark(total_rows=args.rows, chunk_size=args.chunk_size)}")


def main() -> None:
    p = argparse.ArgumentParser(prog="peloton", description="Peloton Tour de France Analytics CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("ingest")
    p1.add_argument("--file", default=None)
    p1.add_argument("--chunk-size", type=int, default=50000)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--riders", type=int, default=320)
    p1.set_defaults(func=cmd_ingest)

    p2 = sub.add_parser("train")
    p2.add_argument("--seed", type=int, default=42)
    p2.set_defaults(func=cmd_train)

    p3 = sub.add_parser("serve")
    p3.add_argument("--host", default="127.0.0.1")
    p3.add_argument("--port", type=int, default=8000)
    p3.add_argument("--reload", action="store_true")
    p3.set_defaults(func=cmd_serve)

    p4 = sub.add_parser("test")
    p4.set_defaults(func=cmd_test)

    p5 = sub.add_parser("colab-zip")
    p5.set_defaults(func=cmd_colab_zip)

    p6 = sub.add_parser("bench")
    p6.add_argument("--rows", type=int, default=5_000_000)
    p6.add_argument("--chunk-size", type=int, default=250_000)
    p6.set_defaults(func=cmd_bench)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
