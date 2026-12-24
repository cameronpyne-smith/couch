import torch

from projects.encoder.masking import MASK_ID, NOT_SCORED, mask_tokens


def batch():
    ids = torch.randint(4, 50368, (64, 512), generator=torch.Generator().manual_seed(1))
    ids[:, 0] = 1
    ids[:, 100] = 2
    ids[:, 500:] = 0
    return ids


def test_about_thirty_percent_of_ordinary_tokens_are_chosen_and_special_tokens_never():
    ids = batch()
    inputs, labels = mask_tokens(ids, torch.Generator().manual_seed(0), 50368)
    chosen = labels != NOT_SCORED
    ordinary = ids > 3
    assert abs(chosen[ordinary].float().mean() - 0.3) < 0.01
    assert not chosen[~ordinary].any()
    assert torch.equal(inputs[~ordinary], ids[~ordinary])


def test_labels_hold_the_original_token_where_chosen_and_the_skip_value_elsewhere():
    ids = batch()
    inputs, labels = mask_tokens(ids, torch.Generator().manual_seed(0), 50368)
    chosen = labels != NOT_SCORED
    assert torch.equal(labels[chosen], ids[chosen])
    assert (labels[~chosen] == -100).all()
    assert torch.equal(inputs[~chosen], ids[~chosen])


def test_of_the_chosen_tokens_eighty_percent_are_masked_ten_swapped_and_ten_left_alone():
    ids = batch()
    inputs, labels = mask_tokens(ids, torch.Generator().manual_seed(0), 50368)
    chosen = labels != NOT_SCORED
    masked = (inputs == MASK_ID)[chosen].float().mean()
    unchanged = (inputs == ids)[chosen].float().mean()
    assert abs(masked - 0.8) < 0.02
    assert abs(unchanged - 0.1) < 0.02
    assert abs(1 - masked - unchanged - 0.1) < 0.02
    swapped = chosen & (inputs != MASK_ID) & (inputs != ids)
    assert inputs[swapped].min() > 3 and inputs[swapped].max() < 50368


def test_the_same_generator_seed_gives_the_same_puzzle_and_the_original_is_not_changed():
    ids = batch()
    before = ids.clone()
    first = mask_tokens(ids, torch.Generator().manual_seed(0), 50368)
    again = mask_tokens(ids, torch.Generator().manual_seed(0), 50368)
    other = mask_tokens(ids, torch.Generator().manual_seed(1), 50368)
    assert torch.equal(ids, before)
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    assert not torch.equal(first[0], other[0])


def test_the_rate_can_be_changed():
    _, labels = mask_tokens(batch(), torch.Generator().manual_seed(0), 50368, rate=0.15)
    assert abs((labels != NOT_SCORED).float().mean() - 0.15 * 498 / 512) < 0.01
