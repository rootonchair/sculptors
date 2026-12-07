"""``sculptors`` command line: ``serve`` and ``env``."""

from __future__ import annotations

import argparse
import platform


def _env() -> None:
    import torch

    import sculptors
    from sculptors.geom.simplify import _has_meshoptimizer

    def has(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except ImportError:
            return False

    accel = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"sculptors {sculptors.__version__}")
    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print(f"torch {torch.__version__} (accelerator: {accel})")
    print(f"sparse backends: {sculptors.sparse.available_backends()} (active: {sculptors.sparse.get_backend()})")
    print(f"optional: meshoptimizer={_has_meshoptimizer()} xatlas={has('xatlas')} trimesh={has('trimesh')} scikit-image={has('skimage')}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="sculptors")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="print versions and available backends")
    s = sub.add_parser("serve", help="serve a pipeline over HTTP")
    s.add_argument("repo", help="pipeline repo id or local folder; 'classical-retopology' for the weight-free baseline")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device", default=None)
    s.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    s.add_argument("--offload", action="store_true", help="enable_model_cpu_offload")
    args = parser.parse_args(argv)

    if args.command == "env":
        return _env()
    import torch

    import sculptors
    from sculptors.serve import serve

    if args.repo == "classical-retopology":
        pipe = sculptors.ClassicalRetopologyPipeline()
    else:
        pipe = sculptors.Pipeline.from_pretrained(args.repo, dtype=getattr(torch, args.dtype) if args.dtype else None)
    if args.offload:
        pipe.enable_model_cpu_offload(args.device)
    elif args.device:
        pipe.to(args.device)
    serve(pipe, args.host, args.port)


if __name__ == "__main__":
    main()
