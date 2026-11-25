import torch

from finetune.sft import IGNORE


def last_prompt_states(hidden, attention_mask, labels):
    mask = (labels == IGNORE) & (attention_mask == 1)
    count = mask.sum(dim=1)
    positions = count - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[rows, positions]
