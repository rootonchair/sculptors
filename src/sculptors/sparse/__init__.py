"""Sparse voxel ops with a pure-PyTorch reference backend and a registry for faster ones."""

from .backend import available_backends, get_backend, register_op, set_backend
from .nn import (
    SparseActivation,
    SparseConv3d,
    SparseCrossAttention,
    SparseDownsample,
    SparseGroupNorm,
    SparseLayerNorm,
    SparseLinear,
    SparseSelfAttention,
    SparseSubdivide,
    coord_embedding,
    sinusoidal_embedding,
)
from .ops import (
    attention_groups,
    kernel_offsets,
    pad_groups,
    sample_sparse_field,
    sparse_attention,
    sparse_conv3d,
    sparse_cross_attention,
    sparse_downsample,
    sparse_subdivide,
)
from .tensor import SparseTensor, coord_key
