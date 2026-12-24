import torch

PAD_ID, CLS_ID, SEP_ID, MASK_ID = 0, 1, 2, 3
SPECIAL_IDS = (PAD_ID, CLS_ID, SEP_ID, MASK_ID)
NOT_SCORED = -100


def mask_tokens(ids, generator, vocabulary_size, rate=0.3, mask_id=MASK_ID, special_ids=SPECIAL_IDS):
    special = torch.isin(ids, torch.tensor(special_ids))
    chosen = (torch.rand(ids.shape, generator=generator) < rate) & ~special
    labels = torch.where(chosen, ids, NOT_SCORED)
    roll = torch.rand(ids.shape, generator=generator)
    random_tokens = torch.randint(len(special_ids), vocabulary_size, ids.shape, generator=generator)
    inputs = ids.clone()
    inputs[chosen & (roll < 0.8)] = mask_id
    swapped = chosen & (roll >= 0.8) & (roll < 0.9)
    inputs[swapped] = random_tokens[swapped]
    return inputs, labels
