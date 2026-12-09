"""IDOL flow transformer: one sequence of latent tokens, image tokens and a camera token, with learned rotary
positions.

Port of ``LatentSeqMMFlowModel`` from https://github.com/speridlabs/idol-sdk (Apache-2.0). Parameter names match the
released ``denoiser.safetensors``. The rotary embedding of every layer is predicted from its input (RePo: three
learned position offsets per head and token), so tokens have no fixed positions. As in the original, the linear
layers of the transformer blocks run in float16 and everything else in float32; the rotary angles use the
real-valued form the original compiles on CUDA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import register_to_config
from ...utils.outputs import BaseOutput
from ..modeling_utils import ModelMixin


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention over `(batch, tokens, heads, head_dim)` tensors, as the original's SDPA path."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


class _LayerNorm32(nn.LayerNorm):
    """A layer norm computed in float32 and cast back to the input's dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type(x.dtype)


class _MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class _FeedForward(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _MLP(nn.Module):
    def __init__(self, channels: int, inner_channels: int, channels_out: int, num_layers: int = 2):
        super().__init__()
        layers = []
        for i in range(num_layers - 1):
            layers += [nn.Linear(channels if i == 0 else inner_channels, inner_channels), nn.GELU(approximate="tanh")]
        layers.append(nn.Linear(inner_channels, channels_out))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _SinusoidalEmbedder(nn.Module):
    """Timestep (or level) embedding: `frequency_embedding_size` sinusoids, cosines first, then an MLP."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256, max_period: float = 10000, two_pi: bool = False):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.frequency_embedding_size, self.max_period, self.two_pi = frequency_embedding_size, max_period, two_pi

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        # computed on the CPU and moved, as the original
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(0, half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        if self.two_pi:
            args = args * 2 * torch.pi
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def _point_embedding(x: torch.Tensor, channels: int, max_res: int = 16) -> torch.Tensor:
    """The original's ``PcdAbsolutePositionEmbedder``: per coordinate, sines then cosines of `channels // 6`
    frequencies (16 octaves, then `max_res` octaves spread over the rest), zero-padded to `channels`."""
    *dims, n = x.shape
    freq_dim = channels // n // 2
    rest = max(0, freq_dim - max_res)
    freqs = 2 ** torch.cat([torch.arange(max_res, dtype=torch.float32),
                            torch.arange(rest, dtype=torch.float32) / rest * max_res])[:freq_dim]
    out = torch.outer(x.reshape(-1), freqs.to(x.device)) * 2 * torch.pi
    embed = torch.cat([torch.sin(out), torch.cos(out)], dim=-1).reshape(*dims, -1)
    if embed.shape[-1] < channels:
        embed = torch.cat([embed, torch.zeros(*dims, channels - embed.shape[-1], device=embed.device)], dim=-1)
    return embed


def _apply_rotary(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels of `x` `(B, L, H, D)` by the angles in `freqs` `(B, L, H, D/2, 2)` (cos, sin)."""
    x0, x1 = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    cos, sin = freqs.unbind(-1)
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2).type_as(x)


def _clamp_mul(x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """`x * f`, written as the original's ``x * tanh(f) + x.detach() * (f - tanh(f))`` so it rounds the same."""
    f_t = f.tanh()
    return x * f_t + x * (f - f_t)


class _RePoRotaryEmbedding(nn.Module):
    """Predicts three position offsets per head and token from the input and turns them into rotary angles; the
    head dimension is split into three groups, one per offset, each with learned frequencies."""

    def __init__(self, model_channels: int, num_heads: int, head_dim: int, hidden_ratio: float = 0.125, max_freq: float = 16.0):
        super().__init__()
        self.num_heads = num_heads
        hidden = int(model_channels * hidden_ratio)
        self.norm = _LayerNorm32(model_channels)
        self.gate_map = nn.Linear(model_channels, hidden, bias=False)
        self.content_map = nn.Linear(model_channels, hidden, bias=False)
        self.act = nn.SiLU()
        self.final_map = nn.Linear(hidden, 3 * num_heads, bias=False)
        d0 = d1 = 2 * (head_dim // 6)
        dims = [d0, d1, head_dim - d0 - d1]
        freqs = [torch.linspace(1.0, float(max_freq), steps=d // 2, dtype=torch.float32) for d in dims]
        self.freqs_0, self.freqs_1, self.freqs_2 = (nn.Parameter(f) for f in freqs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.norm(hidden_states.float())
        out = self.final_map(self.act(self.gate_map(h)) * self.content_map(h))
        b, n, _ = out.shape
        delta = out.reshape(b, n, self.num_heads, 3)
        angles = torch.cat([_clamp_mul(delta[..., i].unsqueeze(-1), f) * torch.pi
                            for i, f in enumerate((self.freqs_0, self.freqs_1, self.freqs_2))], dim=-1)
        return torch.stack([angles.cos(), angles.sin()], dim=-1)


class _RopeAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, channels // num_heads
        self.qkv = nn.Linear(channels, channels * 3)
        self.q_norm = _MultiHeadRMSNorm(self.head_dim, num_heads)
        self.k_norm = _MultiHeadRMSNorm(self.head_dim, num_heads)
        self.out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).unbind(2)
        q = self.q_norm(_apply_rotary(q, rope))  # rotated, then normalised, as the original
        k = self.k_norm(_apply_rotary(k, rope))
        return self.out(_attention(q, k, v).reshape(b, n, c))


class _Block(nn.Module):
    """Self-attention and MLP, modulated by the timestep (adaLN with a learned shift table) or plain."""

    def __init__(self, channels: int, num_heads: int, mlp_ratio: float = 4.0, modulation: bool = True):
        super().__init__()
        self.modulation = modulation
        self.norm1 = _LayerNorm32(channels, elementwise_affine=not modulation, eps=1e-6)
        self.norm2 = _LayerNorm32(channels, elementwise_affine=not modulation, eps=1e-6)
        self.attn = _RopeAttention(channels, num_heads)
        self.mlp = _FeedForward(channels, mlp_ratio)
        if modulation:
            self.shift_table = nn.Parameter(torch.zeros(1, 6 * channels))

    def forward(self, x: torch.Tensor, mod: Optional[torch.Tensor], rope: torch.Tensor) -> torch.Tensor:
        if not self.modulation:
            x = x + self.attn(self.norm1(x), rope)
            return x + self.mlp(self.norm2(x))
        mod = mod + self.shift_table.type(mod.dtype)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        x = x + self.attn(h, rope) * gate_msa.unsqueeze(1)
        h = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        return x + self.mlp(h) * gate_mlp.unsqueeze(1)


@dataclass
class IdolTransformerOutput(BaseOutput):
    """
    Output of [`IdolTransformer`].

    Args:
        sample (`torch.Tensor` of shape `(batch_size, num_tokens, in_channels)`):
            The predicted velocity of the latent tokens.
        camera (`torch.Tensor` of shape `(batch_size, 1, cam_channels)`):
            The predicted velocity of the camera token.
    """

    sample: torch.Tensor
    camera: torch.Tensor


class IdolTransformer(ModelMixin):
    """
    The flow transformer of IDOL. It denoises a latent of `q_token_length` tokens together with a 5-channel
    camera token (the input view), conditioned on DINOv3 and FLUX.2 VAE image tokens.

    The latent tokens (with a learned position code) and the image tokens first pass through `num_refiner_blocks`
    blocks of their own; then the latent, image and camera tokens form one sequence for `num_blocks` blocks. Every
    block takes its rotary angles from a RePo layer that predicts them from the block's input.

    Args:
        q_token_length (`int`, *optional*, defaults to 8192):
            The number of latent tokens.
        in_channels (`int`, *optional*, defaults to 16):
            The channels of a latent token.
        cam_channels (`int`, *optional*, defaults to 5):
            The channels of the camera token.
        model_channels (`int`, *optional*, defaults to 1024):
            The width of the transformer.
        cond_channels (`int`, *optional*, defaults to 1280):
            The channels of the DINOv3 tokens.
        cond2_channels (`int`, *optional*, defaults to 128):
            The channels of the FLUX.2 VAE tokens.
        num_blocks (`int`, *optional*, defaults to 24):
            The blocks over the joint sequence.
        num_refiner_blocks (`int`, *optional*, defaults to 2):
            The blocks of the latent tokens alone and of the image tokens alone, before they are joined.
        num_heads (`int`, *optional*, defaults to 16):
            The attention heads.
        num_head_channels (`int`, *optional*, defaults to 64):
            The channels of a head, for the rotary embedding.
        mlp_ratio (`float`, *optional*, defaults to 4.0):
            The hidden width of the MLPs over `model_channels`.
        torso_dtype (`str`, *optional*):
            The dtype the blocks' linear layers run in, applied by `from_pretrained(dtype="auto")`.
    """

    _torso = ("blocks", "noise_refiner", "context_refiner")

    @register_to_config
    def __init__(self, q_token_length: int = 8192, in_channels: int = 16, cam_channels: int = 5, model_channels: int = 1024,
                 cond_channels: int = 1280, cond2_channels: int = 128, num_blocks: int = 24, num_refiner_blocks: int = 2,
                 num_heads: int = 16, num_head_channels: int = 64, mlp_ratio: float = 4.0, torso_dtype: Optional[str] = None):
        super().__init__()

        def blocks(count, modulation=True):
            return nn.ModuleList([_Block(model_channels, num_heads, mlp_ratio, modulation) for _ in range(count)])

        def rope_layers(count):
            return nn.ModuleList([_RePoRotaryEmbedding(model_channels, num_heads, num_head_channels) for _ in range(count)])

        self.t_embedder = _SinusoidalEmbedder(model_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.cond_embedder = nn.Linear(cond_channels, model_channels)
        self.cond_embedder2 = nn.Linear(cond2_channels, model_channels)
        self.register_buffer("pos_pe", torch.zeros(1, q_token_length, 3))
        self.noise_repo_layers = rope_layers(num_refiner_blocks)
        self.context_repo_layers = rope_layers(num_refiner_blocks)
        self.repo_layers = rope_layers(num_blocks)
        self.noise_refiner = blocks(num_refiner_blocks)
        self.context_refiner = blocks(num_refiner_blocks, modulation=False)
        self.cam_refiner = _MLP(cam_channels, model_channels, model_channels, num_refiner_blocks)
        self.blocks = blocks(num_blocks)
        self.shift_table = nn.Parameter(torch.zeros(1, 2, model_channels))
        self.out_layer = nn.Linear(model_channels, in_channels)
        self.cam_out_layer = nn.Linear(model_channels, cam_channels)

    @property
    def latent_shape(self) -> Tuple[int, int]:
        """`Tuple[int, int]`: The shape of one latent, `(q_token_length, in_channels)`."""
        return self.config["q_token_length"], self.config["in_channels"]

    def forward(self, hidden_states: torch.Tensor, camera: torch.Tensor, timestep: torch.Tensor, image_tokens: torch.Tensor,
                vae_tokens: torch.Tensor, return_dict: bool = True) -> Union[IdolTransformerOutput, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Predict the velocities of the latent and the camera token.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, q_token_length, in_channels)`):
                The noisy latent, in float32.
            camera (`torch.Tensor` of shape `(batch_size, 1, cam_channels)`):
                The noisy camera token, in float32.
            timestep (`torch.Tensor` of shape `(batch_size,)`):
                The noise level times 1000 (1000 is pure noise).
            image_tokens (`torch.Tensor` of shape `(batch_size, num_image_tokens, cond_channels)`):
                The DINOv3 tokens, layer-normalised.
            vae_tokens (`torch.Tensor` of shape `(batch_size, num_image_tokens, cond2_channels)`):
                The FLUX.2 VAE tokens, aligned with `image_tokens`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`~models.transformers.transformer_idol.IdolTransformerOutput`].

        Returns:
            [`~models.transformers.transformer_idol.IdolTransformerOutput`] or `tuple`: `(sample, camera)`.
        """
        half = self.torso_dtype
        h_x = self.input_layer(hidden_states).type(half)
        h_cond = (self.cond_embedder(image_tokens) + self.cond_embedder2(vae_tokens)).type(half)
        t_emb = self.t_embedder(timestep)
        t_mod = self.adaLN_modulation(t_emb).type(half)
        h_x = h_x + _point_embedding(self.pos_pe, self.config["model_channels"]).type(half)
        for repo, block in zip(self.noise_repo_layers, self.noise_refiner):
            h_x = block(h_x, t_mod, repo(h_x))
        for repo, block in zip(self.context_repo_layers, self.context_refiner):
            h_cond = block(h_cond, None, repo(h_cond))
        h_cam = self.cam_refiner(camera).type(half)
        h = torch.cat([h_x, h_cond, h_cam], dim=1)
        for repo, block in zip(self.repo_layers, self.blocks):
            h = block(h, t_mod, repo(h))
        h_x = h[:, :hidden_states.shape[1]].type(hidden_states.dtype)
        h_x = F.layer_norm(h_x, h_x.shape[-1:])
        h_cam = h[:, -camera.shape[1]:].type(camera.dtype)
        h_cam = F.layer_norm(h_cam, h_cam.shape[-1:])
        shift, scale = (self.shift_table + t_emb.unsqueeze(1)).chunk(2, dim=1)
        sample = self.out_layer(h_x * (1 + scale) + shift)
        cam = self.cam_out_layer(h_cam * (1 + scale) + shift)
        if not return_dict:
            return sample, cam
        return IdolTransformerOutput(sample=sample, camera=cam)
