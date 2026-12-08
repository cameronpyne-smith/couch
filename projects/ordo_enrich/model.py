import math

import torch
import torch.nn as nn

from model import MLP, Dropout, LayerNorm, Linear, ModelConfig


def masked_attention(query, key, value, keep):
    head_dim = query.shape[-1]
    scores = (
        query @ key.transpose(-2, -1) / math.sqrt(head_dim)
    )  # transpose turns (T, d) into (d, T). divide by sqrt(d) to 'normalise' the dot product so weighting isn't so skewed
    scores = scores.masked_fill(~keep[:, None, None, :], float("-inf"))
    scores = scores - scores.amax(
        dim=-1, keepdim=True
    )  # subtract largest score from the row, "per row" is dim=-1
    weights = torch.exp(scores)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights @ value


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        C = config.n_embedding_dimension
        assert C % config.n_head == 0, "C must divide evenly by n_head"
        self.qkv_projection = Linear(C, 3 * C)
        self.output_projection = Linear(C, C)
        self.dropout = Dropout(config.dropout)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        head_dim = C // self.config.n_head
        query, key, value = (part.view(B, T, self.config.n_head, head_dim).transpose(1, 2) for part in self.qkv_projection(x).split(C, dim=-1))
        out = masked_attention(query, key, value, keep)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.output_projection(out))


class EncoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = SelfAttention(config)
        self.mlp = MLP(config)
        self.layer_norm_1 = LayerNorm(config.n_embedding_dimension)
        self.layer_norm_2 = LayerNorm(config.n_embedding_dimension)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.layer_norm_1(x), keep)
        x = x + self.mlp(self.layer_norm_2(x))
        return x
