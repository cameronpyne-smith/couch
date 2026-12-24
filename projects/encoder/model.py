import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from model import Embedding, Linear


@dataclass
class EncoderConfig:
    vocabulary_size: int = 50368
    width: int = 512
    layers: int = 19
    heads: int = 8
    inner_width: int = 768
    max_length: int = 512
    rotary_theta: float = 160_000.0
    local_window: int | None = None
    global_every: int = 3


class Norm(nn.Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(variance + self.eps) * self.gain


def rotary_angles(length, head_width, theta=160_000.0, device=None):
    pairs = head_width // 2
    speeds = 1.0 / theta ** (torch.arange(pairs, device=device) / pairs)
    return torch.outer(torch.arange(length, device=device).float(), speeds)


def rotate(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)


def within_window(length, window, device=None):
    positions = torch.arange(length, device=device)
    return (positions[:, None] - positions[None, :]).abs() <= window


def may_attend(keep, window=None):
    allowed = keep[:, None, None, :]
    if window is None:
        return allowed
    length = keep.shape[-1]
    itself = torch.eye(length, dtype=torch.bool, device=keep.device)
    return (allowed & within_window(length, window, keep.device)) | itself


def masked_attention(query, key, value, keep, window=None):
    head_width = query.shape[-1]
    scores = query @ key.transpose(-2, -1) / math.sqrt(head_width)
    scores = scores.masked_fill(~may_attend(keep, window), float("-inf"))
    scores = scores - scores.amax(dim=-1, keepdim=True)
    weights = torch.exp(scores)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights @ value


def kernel_attention(query, key, value, keep, window=None):
    return nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=may_attend(keep, window))


class SelfAttention(nn.Module):
    def __init__(self, config: EncoderConfig, window: int | None = None):
        super().__init__()
        assert config.width % config.heads == 0, "width must divide evenly by heads"
        self.heads = config.heads
        self.window = window
        self.rotary_theta = config.rotary_theta
        self.qkv_projection = Linear(config.width, 3 * config.width, bias=False)
        self.output_projection = Linear(config.width, config.width, bias=False)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        query, key, value = (part.view(B, T, self.heads, C // self.heads).transpose(1, 2) for part in self.qkv_projection(x).split(C, dim=-1))
        angles = rotary_angles(T, C // self.heads, self.rotary_theta, x.device)
        out = kernel_attention(rotate(query, angles), rotate(key, angles), value, keep, self.window)
        return self.output_projection(out.transpose(1, 2).contiguous().view(B, T, C))


def exact_gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


class FeedForward(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.expand = Linear(config.width, 2 * config.inner_width, bias=False)
        self.project_back = Linear(config.inner_width, config.width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.expand(x).chunk(2, dim=-1)
        return self.project_back(exact_gelu(value) * gate)


class EncoderBlock(nn.Module):
    def __init__(self, config: EncoderConfig, first: bool = False, window: int | None = None):
        super().__init__()
        self.attention_norm = nn.Identity() if first else Norm(config.width)
        self.attention = SelfAttention(config, window)
        self.feed_forward_norm = Norm(config.width)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), keep)
        return x + self.feed_forward(self.feed_forward_norm(x))


def window_of(config: EncoderConfig, layer: int):
    return None if layer % config.global_every == 0 else config.local_window


class Encoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.token_embedding = Embedding(config.vocabulary_size, config.width)
        self.embedding_norm = Norm(config.width)
        self.blocks = nn.ModuleList([EncoderBlock(config, first=(number == 0), window=window_of(config, number)) for number in range(config.layers)])
        self.final_norm = Norm(config.width)

    def forward(self, ids: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        x = self.embedding_norm(self.token_embedding(ids))
        for block in self.blocks:
            x = block(x, keep)
        return self.final_norm(x)


class PredictionHead(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.dense = Linear(config.width, config.width, bias=False)
        self.norm = Norm(config.width)
        self.bias = nn.Parameter(torch.zeros(config.vocabulary_size))

    def forward(self, vectors: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        return self.norm(exact_gelu(self.dense(vectors))) @ table.T + self.bias


class MaskedLanguageModel(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.encoder = Encoder(config)
        self.head = PredictionHead(config)

    def scores(self, ids: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(ids, keep), self.encoder.token_embedding.weight)

    def forward(self, ids: torch.Tensor, keep: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        scored = labels != -100
        scores = self.head(self.encoder(ids, keep)[scored], self.encoder.token_embedding.weight)
        return nn.functional.cross_entropy(scores.float(), labels[scored])
