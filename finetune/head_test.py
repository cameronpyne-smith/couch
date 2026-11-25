import torch

from finetune.head import last_prompt_states
from finetune.sft import IGNORE


I = IGNORE


def test_last_prompt_states_picks_the_last_prompt_token_of_each_row():
    hidden = torch.arange(2 * 7 * 3).reshape(2, 7, 3).float()
    attention_mask = torch.tensor([
        [1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0, 0],
    ])
    labels = torch.tensor([
        [I, I, I, 7, 9, I, I],
        [I, I, I, I, I, I, I],
    ])
    result = last_prompt_states(hidden, attention_mask, labels)
    assert torch.equal(result[0], hidden[0, 2])
    assert torch.equal(result[1], hidden[1, 3])
