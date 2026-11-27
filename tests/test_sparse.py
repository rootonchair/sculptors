"""Unit layer: sparse ops against their dense equivalents."""

import pytest
import torch
import torch.nn.functional as F

import sculptors
from sculptors.sparse import (
    SparseConv3d,
    SparseGroupNorm,
    SparseSelfAttention,
    SparseTensor,
    attention_groups,
    register_op,
    sample_sparse_field,
    sparse_downsample,
    sparse_subdivide,
)

TOL = 1e-5


@pytest.fixture
def x():
    torch.manual_seed(0)
    mask = torch.rand(2, 10, 10, 10) > 0.6
    dense = torch.randn(2, 4, 10, 10, 10) * mask[:, None]
    return SparseTensor.from_dense(dense, mask), dense, mask


def at(dense, coords):
    c = coords.long()
    return dense[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]]


def test_roundtrip_and_lookup(x):
    st, dense, _ = x
    assert torch.equal(st.dense(), dense)
    assert torch.equal(st.lookup(st.coords), torch.arange(len(st)))
    outside = torch.tensor([[0, -1, 0, 0], [0, 10, 0, 0]])
    assert (st.lookup(outside) == -1).all()


def test_layout_conversion(x):
    st, _, _ = x
    idx, feats = st.to_layout("bzyx")
    back = SparseTensor.from_layout(idx, feats, st.resolution, "bzyx")
    assert torch.equal(back.coords, st.coords)


@pytest.mark.parametrize("kernel,stride,dense_pad", [(3, 1, 1), (2, 2, 0), (5, 1, 2)])
def test_conv_matches_dense(x, kernel, stride, dense_pad):
    st, dense, _ = x
    ref = torch.nn.Conv3d(4, 6, kernel, stride=stride, padding=dense_pad)
    conv = SparseConv3d(4, 6, kernel, stride=stride)
    conv.load_dense_weight(ref.weight.data)
    conv.bias.data.copy_(ref.bias.data)
    out = conv(st)
    assert out.resolution == 10 // stride
    assert (out.feats - at(ref(dense), out.coords)).abs().max() < TOL


def test_conv_cache_is_shared(x):
    st, _, _ = x
    conv = SparseConv3d(4, 4)
    out = conv(st)
    assert out._cache is st._cache and ("subm", 3, 1, 1) in st._cache


def test_downsample_matches_masked_pool(x):
    st, dense, mask = x
    out = sparse_downsample(st, 2, "mean")
    summed = F.avg_pool3d(dense, 2) * 8
    count = F.avg_pool3d(mask[:, None].float(), 2) * 8
    assert (out.feats - at(summed / count.clamp(min=1), out.coords)).abs().max() < TOL
    out = sparse_downsample(st, 2, "max")
    ref = F.max_pool3d(dense.masked_fill(~mask[:, None], float("-inf")), 2)
    assert (out.feats - at(ref, out.coords)).abs().max() < TOL


def test_subdivide(x):
    st, dense, _ = x
    up = sparse_subdivide(st, 2)
    assert len(up) == 8 * len(st) and up.resolution == 20
    assert (up.feats - at(F.interpolate(dense, scale_factor=2, mode="nearest"), up.coords)).abs().max() < TOL
    reference = up.coords[::3]
    pruned = sparse_subdivide(st, 2, reference=reference)
    assert len(pruned) == reference.shape[0]
    shuffled = sparse_subdivide(st.replace(st.feats.repeat(1, 2)), 2, mode="shuffle")
    assert shuffled.feats.shape == (8 * len(st), 1)


def test_full_attention_matches_dense(x):
    st, _, _ = x
    attn = SparseSelfAttention(4, num_heads=2)
    out = attn(st)
    for b in range(2):
        sel = st.coords[:, 0] == b
        q, k, v = attn.qkv(st.feats[sel]).chunk(3, -1)
        heads = lambda t: t.view(1, -1, 2, 2).transpose(1, 2)
        ref = attn.proj(F.scaled_dot_product_attention(heads(q), heads(k), heads(v)).transpose(1, 2).reshape(-1, 4))
        assert (out.feats[sel] - ref).abs().max() < TOL


@pytest.mark.parametrize("mode", ["windowed", "serialized"])
def test_local_attention_stays_in_group(x, mode):
    st, _, _ = x
    attn = SparseSelfAttention(4, num_heads=2, mode=mode, window_size=5, patch_size=64)
    groups = attention_groups(st, mode, window_size=5, patch_size=64)
    assert all(len(set(st.coords[groups == g, 0].tolist())) == 1 for g in groups.unique())  # never across batch items
    base = attn(st).feats
    g0 = groups == groups[0]
    perturbed = st.feats.clone()
    perturbed[~g0] += 1.0
    assert torch.allclose(attn(st.replace(perturbed)).feats[g0], base[g0], atol=TOL)


def test_group_norm_matches_dense_per_item(x):
    st, _, _ = x
    out = SparseGroupNorm(2, 4)(st)
    for b in range(2):
        sel = st.coords[:, 0] == b
        ref = F.group_norm(st.feats[sel].T[None], 2)[0].T
        assert (out.feats[sel] - ref).abs().max() < 1e-4


def test_sample_sparse_field():
    coords = torch.tensor([[0, 1, 1, 1], [0, 2, 1, 1]])
    st = SparseTensor(coords, torch.tensor([[0.0], [1.0]]), 4)
    pts = torch.tensor([[1.5, 1.5, 1.5], [2.0, 1.5, 1.5], [2.5, 1.5, 1.5], [0.2, 3.5, 3.5]])
    values, hit = sample_sparse_field(st, pts)
    assert torch.allclose(values[:3, 0], torch.tensor([0.0, 0.5, 1.0]), atol=1e-6)
    assert hit.tolist() == [True, True, True, False]


def test_backend_registry(x):
    st, _, _ = x
    calls = []

    @register_op("sparse_downsample", backend="fake", priority=10)
    def fake(*args, **kwargs):
        calls.append(1)
        return sculptors.sparse.backend._REGISTRY["sparse_downsample"]["reference"][1](*args, **kwargs)

    try:
        sparse_downsample(st)
        assert calls == [1]  # auto picks the highest priority
        sculptors.set_backend("reference")
        sparse_downsample(st)
        assert calls == [1]
        with pytest.raises(ValueError):
            sculptors.set_backend("nope")
    finally:
        sculptors.set_backend("auto")
        del sculptors.sparse.backend._REGISTRY["sparse_downsample"]["fake"]
