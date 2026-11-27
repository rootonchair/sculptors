"""Time the reference sparse backend on a surface-like voxel set.

    python examples/benchmark_sparse.py --resolution 256 --channels 64 --device cpu

Voxels are a spherical shell, which has the occupancy pattern of a real shape
latent (N grows with resolution^2). Run this on the target GPU next to a
model's original CUDA stack to check the Phase 0 targets.
"""

import argparse
import time

import torch

from sculptors.sparse import SparseConv3d, SparseSelfAttention, SparseTensor, sparse_downsample, sparse_subdivide


def shell(resolution: int, channels: int, device: str, dtype: torch.dtype) -> SparseTensor:
    g = torch.arange(resolution, device=device) - (resolution - 1) / 2
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")
    r = torch.sqrt(x**2 + y**2 + z**2)
    coords = ((r - 0.35 * resolution).abs() < 1.0).nonzero()
    coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)
    return SparseTensor(coords, torch.randn(coords.shape[0], channels, device=device, dtype=dtype), resolution)


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def bench(name: str, fn, device: str, repeats: int) -> None:
    fn()  # warm-up: builds and caches the neighbour maps
    sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync(device)
    print(f"  {name:<34} {(time.perf_counter() - start) / repeats * 1000:9.2f} ms")


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    dtype = getattr(torch, args.dtype)
    x = shell(args.resolution, args.channels, args.device, dtype)
    print(f"{len(x)} voxels at {args.resolution}^3, {args.channels} channels, {args.device}, {args.dtype}")

    conv = SparseConv3d(args.channels, args.channels).to(args.device, dtype)
    down = SparseConv3d(args.channels, args.channels, kernel_size=2, stride=2).to(args.device, dtype)
    window = SparseSelfAttention(args.channels, 8, mode="windowed", window_size=8).to(args.device, dtype)
    serial = SparseSelfAttention(args.channels, 8, mode="serialized", patch_size=1024).to(args.device, dtype)

    start = time.perf_counter()
    conv(x)
    sync(args.device)
    print(f"  {'submanifold conv 3^3 (first call)':<34} {(time.perf_counter() - start) * 1000:9.2f} ms")
    bench("submanifold conv 3^3 (cached)", lambda: conv(x), args.device, args.repeats)
    bench("strided conv 2^3 / 2", lambda: down(x), args.device, args.repeats)
    bench("mean downsample / 2", lambda: sparse_downsample(x), args.device, args.repeats)
    bench("subdivide x 2", lambda: sparse_subdivide(x), args.device, args.repeats)
    bench("windowed attention (8^3)", lambda: window(x), args.device, args.repeats)
    bench("serialized attention (1024)", lambda: serial(x), args.device, args.repeats)
    coarse = sparse_downsample(sparse_downsample(sparse_downsample(x)))
    full = SparseSelfAttention(args.channels, 8).to(args.device, dtype)
    bench(f"full attention ({len(coarse)} voxels)", lambda: full(coarse), args.device, args.repeats)


if __name__ == "__main__":
    main()
