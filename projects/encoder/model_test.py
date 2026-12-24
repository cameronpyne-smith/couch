import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GELU

import projects.encoder.model as encoder_model
from projects.encoder.model import Encoder, EncoderConfig, FeedForward, MaskedLanguageModel, Norm, exact_gelu, kernel_attention, masked_attention, may_attend, rotary_angles, rotate

TINY = EncoderConfig(vocabulary_size=100, width=32, layers=2, heads=4, inner_width=48, max_length=16)


def test_encoder_gives_one_vector_of_the_model_width_per_token():
    torch.manual_seed(0)
    ids = torch.randint(0, 100, (2, 7))
    assert Encoder(TINY)(ids, torch.ones(2, 7, dtype=torch.bool)).shape == (2, 7, 32)


def test_a_sentence_gets_the_same_vectors_alone_as_padded_inside_a_batch():
    torch.manual_seed(0)
    encoder = Encoder(TINY)
    short = torch.randint(0, 100, (1, 4))
    alone = encoder(short, torch.ones(1, 4, dtype=torch.bool))
    ids = torch.cat([torch.cat([short, torch.randint(0, 100, (1, 3))], dim=1), torch.randint(0, 100, (1, 7))])
    keep = torch.ones(2, 7, dtype=torch.bool)
    keep[0, 4:] = False
    assert torch.allclose(encoder(ids, keep)[0, :4], alone[0], atol=1e-5)


def test_ignoring_keep_would_change_the_vectors_so_the_padding_test_can_fail():
    torch.manual_seed(0)
    encoder = Encoder(TINY)
    ids = torch.randint(0, 100, (1, 7))
    keep = torch.ones(1, 7, dtype=torch.bool)
    everything = encoder(ids, keep)
    keep[0, 4:] = False
    assert not torch.allclose(encoder(ids, keep)[0, :4], everything[0, :4], atol=1e-5)


def test_the_full_size_encoder_has_the_weights_counted_by_hand():
    width, inner = 512, 768
    embeddings = 50368 * width
    attention = width * 3 * width + width * width
    feed_forward = width * 2 * inner + inner * width
    block = attention + feed_forward + 2 * width
    embedding_norm = final_norm = width
    missing_first_attention_norm = width
    assert block == 2_229_248
    counted = sum(weights.numel() for weights in Encoder(EncoderConfig()).parameters())
    assert counted == embeddings + embedding_norm + 19 * block - missing_first_attention_norm + final_norm == 68_144_640


def test_no_weight_in_the_model_is_a_bias():
    assert not [name for name, _ in Encoder(TINY).named_parameters() if "bias" in name]


def test_only_the_first_block_has_no_attention_norm():
    blocks = Encoder(TINY).blocks
    assert isinstance(blocks[0].attention_norm, nn.Identity)
    assert all(isinstance(block.attention_norm, Norm) for block in blocks[1:])


def test_a_zero_gate_silences_the_feed_forward_block_whatever_the_input():
    torch.manual_seed(0)
    block = FeedForward(TINY)
    x = torch.randn(2, 5, 32)
    assert block(x).abs().max() > 0
    with torch.no_grad():
        block.expand.weight[TINY.inner_width :] = 0
    assert block(x).abs().max() == 0


def test_exact_gelu_matches_the_library_and_differs_slightly_from_the_tanh_form():
    x = torch.linspace(-4, 4, 81)
    assert torch.allclose(exact_gelu(x), F.gelu(x), atol=1e-6)
    difference = (exact_gelu(x) - GELU()(x)).abs().max()
    assert 1e-5 < difference < 1e-2


def test_angles_are_zero_at_position_zero_and_the_first_pair_turns_one_radian_per_position():
    angles = rotary_angles(10, 64)
    assert angles.shape == (10, 32)
    assert torch.equal(angles[0], torch.zeros(32))
    assert torch.allclose(angles[:, 0], torch.arange(10).float())
    assert torch.allclose(angles[1, 16], torch.tensor(1 / 160_000**0.5))
    assert torch.allclose(angles[6], 2 * angles[3])


def test_rotation_leaves_position_zero_alone_and_keeps_every_length():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 10, 64)
    turned = rotate(x, rotary_angles(10, 64))
    assert torch.equal(turned[:, :, 0], x[:, :, 0])
    assert not torch.allclose(turned[:, :, 1], x[:, :, 1])
    assert torch.allclose(turned.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_the_score_between_two_rotated_vectors_depends_only_on_the_gap_between_their_positions():
    torch.manual_seed(0)
    query, key = torch.randn(64), torch.randn(64)
    angles = rotary_angles(20, 64, theta=100.0)
    score = lambda query_position, key_position: rotate(query, angles[query_position]) @ rotate(key, angles[key_position])
    assert torch.allclose(score(3, 7), score(10, 14), atol=1e-5)
    assert not torch.allclose(score(3, 7), score(3, 8), atol=1e-3)
    assert not torch.allclose(score(3, 7), score(7, 3), atol=1e-3)


def test_token_order_changes_the_vectors_and_would_not_without_the_rotation(monkeypatch):
    torch.manual_seed(0)
    encoder = Encoder(TINY)
    with torch.no_grad():
        for block in encoder.blocks:
            for weights in block.attention.qkv_projection.parameters():
                weights.mul_(50)
    ids = torch.randint(0, 100, (1, 7))
    swapped = ids.clone()
    swapped[0, 1], swapped[0, 5] = ids[0, 5], ids[0, 1]
    keep = torch.ones(1, 7, dtype=torch.bool)
    assert not torch.allclose(encoder(ids, keep)[0, 3], encoder(swapped, keep)[0, 3], atol=1e-2)
    monkeypatch.setattr(encoder_model, "rotate", lambda x, angles: x)
    assert torch.allclose(encoder(ids, keep)[0, 3], encoder(swapped, keep)[0, 3], atol=1e-5)


def test_the_combined_table_is_true_only_where_the_key_is_real_and_inside_the_window():
    keep = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    assert may_attend(keep).shape == (2, 1, 1, 5)
    table = may_attend(keep, window=1)
    assert table.shape == (2, 1, 5, 5)
    assert table[0, 0, 3].tolist() == [False, False, True, True, False]
    assert table[1, 0, 3].tolist() == [False, False, True, True, True]
    assert table[0, 0, 4].tolist() == [False, False, False, True, True]


def test_the_built_in_kernel_gives_the_same_vectors_as_the_hand_written_attention():
    torch.manual_seed(0)
    query, key, value = torch.randn(3, 2, 4, 9, 16).unbind(0)
    keep = torch.ones(2, 9, dtype=torch.bool)
    keep[0, 6:] = False
    for window in (None, 2):
        assert torch.allclose(kernel_attention(query, key, value, keep, window), masked_attention(query, key, value, keep, window), atol=1e-5)
    assert not torch.allclose(kernel_attention(query, key, value, keep, 2), kernel_attention(query, key, value, keep), atol=1e-3)


def test_padding_far_outside_the_window_leaves_the_real_tokens_unchanged_and_finite():
    torch.manual_seed(0)
    encoder = Encoder(EncoderConfig(vocabulary_size=100, width=32, layers=4, heads=4, inner_width=48, local_window=2))
    short = torch.randint(0, 100, (1, 4))
    alone = encoder(short, torch.ones(1, 4, dtype=torch.bool))
    ids = torch.cat([short, torch.randint(0, 100, (1, 12))], dim=1)
    keep = torch.zeros(1, 16, dtype=torch.bool)
    keep[0, :4] = True
    padded = encoder(ids, keep)
    assert torch.isfinite(padded).all()
    assert torch.allclose(padded[0, :4], alone[0], atol=1e-5)


def puzzle():
    torch.manual_seed(0)
    ids = torch.randint(4, 100, (2, 12))
    labels = torch.full((2, 12), -100)
    labels[0, 3], labels[1, 7], labels[1, 9] = ids[0, 3], ids[1, 7], ids[1, 9]
    return ids, torch.ones(2, 12, dtype=torch.bool), labels


def test_an_untrained_model_is_about_as_surprised_as_a_uniform_guess_over_the_vocabulary():
    ids, keep, labels = puzzle()
    assert abs(MaskedLanguageModel(TINY)(ids, keep, labels).item() - math.log(100)) < 0.1


def test_scoring_only_the_chosen_positions_equals_scoring_everything_and_skipping_the_rest():
    ids, keep, labels = puzzle()
    model = MaskedLanguageModel(TINY)
    everything = F.cross_entropy(model.scores(ids, keep).view(-1, 100), labels.view(-1), ignore_index=-100)
    assert torch.allclose(model(ids, keep, labels), everything, atol=1e-6)


def test_the_head_reuses_the_embedding_table_so_it_adds_only_a_dense_layer_a_norm_and_a_bias():
    model = MaskedLanguageModel(TINY)
    count = lambda module: sum(weights.numel() for weights in module.parameters())
    assert count(model) - count(model.encoder) == 32 * 32 + 32 + 100
    ids, keep, labels = puzzle()
    model(ids, keep, labels).backward()
    assert model.encoder.token_embedding.weight.grad[5].abs().sum() > 0 and 5 not in ids


def test_a_few_steps_on_one_puzzle_bring_the_loss_well_down():
    ids, keep, labels = puzzle()
    model = MaskedLanguageModel(TINY)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = model(ids, keep, labels).item()
    for _ in range(30):
        loss = model(ids, keep, labels)
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()
    assert loss.item() < 0.2 * first
