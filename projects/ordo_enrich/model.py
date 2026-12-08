import math

import torch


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
