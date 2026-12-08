"""HashTokenizer and HashTextEncoder: stand-ins for a tokenizer and a text encoder, for tests without downloads.

Self-contained on purpose. The tokenizer needs no vocabulary file: a word's id is a hash of its letters.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import List, Optional, Union

import torch
import torch.nn as nn

from ..configuration_utils import ConfigMixin, register_to_config
from ..models.modeling_utils import ModelMixin
from ..processing_utils import BatchFeature
from ..utils.outputs import BaseOutput


class HashTokenizer(ConfigMixin):
    """Words to ids by hashing, padded to ``model_max_length``. Id 0 pads, id 1 ends the text."""

    config_name = "tokenizer_config.json"

    @register_to_config
    def __init__(self, vocab_size: int = 256, model_max_length: int = 8):
        self.vocab_size, self.model_max_length = vocab_size, model_max_length

    def __call__(self, text: Union[str, List[str]], max_length: Optional[int] = None, truncation: bool = True, **kwargs) -> BatchFeature:
        rows = [[2 + zlib.crc32(word.encode()) % (self.vocab_size - 2) for word in item.lower().split()] + [1]
                for item in ([text] if isinstance(text, str) else text)]
        length = (max_length or self.model_max_length) if truncation else max(len(row) for row in rows)
        rows = [row[: length - 1] + [1] if len(row) > length else row + [0] * (length - len(row)) for row in rows]
        return BatchFeature(input_ids=torch.tensor(rows, dtype=torch.long))

    def batch_decode(self, ids) -> List[str]:
        """The ids as text: the words are not recoverable from their hashes, so each is shown as its id."""
        return [" ".join(f"<{int(i)}>" for i in row if int(i) > 1) for row in ids]


@dataclass
class HashTextEncoderOutput(BaseOutput):
    last_hidden_state: torch.Tensor


class HashTextEncoder(ModelMixin):
    """Token ids to tokens: an embedding, a position embedding and one transformer layer."""

    @register_to_config
    def __init__(self, vocab_size: int = 256, max_length: int = 8, dim: int = 16, num_heads: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_length, dim) * 0.02)
        self.layer = nn.TransformerEncoderLayer(dim, num_heads, dim * 2, dropout=0.0, batch_first=True)

    def forward(self, input_ids: torch.Tensor, return_dict: bool = True):
        tokens = self.layer(self.embed(input_ids) + self.pos_embed[:, : input_ids.shape[1]])
        return HashTextEncoderOutput(tokens) if return_dict else (tokens,)
