import torch

from model import ModelConfig
from projects.ordo_enrich.model import EncoderBlock, masked_attention


def vectors(length):
    return torch.randn(2, 2, length, 4)


def test_padding_does_not_change_the_output_of_real_tokens():
    torch.manual_seed(0)
    query, key, value = vectors(3), vectors(3), vectors(3)
    alone = masked_attention(query, key, value, torch.ones(2, 3, dtype=torch.bool))
    padded = [torch.cat([real, vectors(2)], dim=2) for real in (query, key, value)]
    keep = torch.tensor([[True, True, True, False, False]] * 2)
    assert torch.allclose(masked_attention(*padded, keep)[:, :, :3], alone, atol=1e-6)


def test_each_sentence_in_a_batch_has_its_own_padding():
    torch.manual_seed(0)
    query, key, value = vectors(4), vectors(4), vectors(4)
    keep = torch.tensor([[True, True, True, True], [True, True, False, False]])
    together = masked_attention(query, key, value, keep)
    short = masked_attention(query[1:, :, :2], key[1:, :, :2], value[1:, :, :2], torch.ones(1, 2, dtype=torch.bool))
    full = masked_attention(query[:1], key[:1], value[:1], torch.ones(1, 4, dtype=torch.bool))
    assert torch.allclose(together[1:, :, :2], short, atol=1e-6)
    assert torch.allclose(together[:1], full, atol=1e-6)


def test_a_token_sees_the_tokens_after_it():
    torch.manual_seed(0)
    query, key, value = vectors(3), vectors(3), vectors(3)
    keep = torch.ones(2, 3, dtype=torch.bool)
    before = masked_attention(query, key, value, keep)
    value[:, :, 2] += 1.0
    after = masked_attention(query, key, value, keep)
    assert not torch.allclose(before[:, :, 0], after[:, :, 0])


def test_weights_over_the_real_tokens_sum_to_one():
    torch.manual_seed(0)
    keep = torch.tensor([[True, True, False], [True, True, True]])
    out = masked_attention(vectors(3), vectors(3), torch.ones(2, 2, 3, 4), keep)
    assert torch.allclose(out, torch.ones(2, 2, 3, 4), atol=1e-6)


def test_a_block_gives_real_tokens_the_same_output_with_or_without_padding():
    torch.manual_seed(0)
    block = EncoderBlock(ModelConfig(n_head=2, n_embedding_dimension=8)).eval()
    real = torch.randn(2, 3, 8)
    alone = block(real, torch.ones(2, 3, dtype=torch.bool))
    padded = block(torch.cat([real, torch.randn(2, 2, 8)], dim=1), torch.tensor([[True, True, True, False, False]] * 2))
    assert torch.allclose(padded[:, :3], alone, atol=1e-5)


def test_a_block_keeps_the_shape_of_its_input():
    block = EncoderBlock(ModelConfig(n_head=2, n_embedding_dimension=8)).eval()
    assert block(torch.randn(2, 5, 8), torch.ones(2, 5, dtype=torch.bool)).shape == (2, 5, 8)
