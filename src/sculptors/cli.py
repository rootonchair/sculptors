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
    print(f"transformers {__import__('transformers').__version__}, opencv {__import__('cv2').__version__}, pyfqmr={has('pyfqmr')}")
    optional = {"xatlas": "xatlas", "trimesh": "trimesh", "scikit-image": "skimage", "fast-simplification": "fast_simplification",
                "pyfqmr-triflow": "pyfqmr_triflow"}
    print("optional: meshoptimizer=" + str(_has_meshoptimizer()) + " " + " ".join(f"{k}={has(m)}" for k, m in optional.items()))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="sculptors")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="print versions and available backends")
    s = sub.add_parser("serve", help="serve a pipeline over HTTP")
    s.add_argument("repo", help="pipeline repo id or local folder")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device", default=None)
    s.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"],
                   help="auto: the precision the authors run the model in")
    s.add_argument("--offload", action="store_true", help="enable_model_cpu_offload")
    args = parser.parse_args(argv)

    if args.command == "env":
        return _env()
    import torch

    import sculptors
    from sculptors.serve import serve

    pipe = sculptors.Pipeline.from_pretrained(args.repo, dtype=args.dtype if args.dtype == "auto" else getattr(torch, args.dtype))
    if args.offload:
        pipe.enable_model_cpu_offload(args.device)
    elif args.device:
        pipe.to(args.device)
    serve(pipe, args.host, args.port)


if __name__ == "__main__":
    main()
