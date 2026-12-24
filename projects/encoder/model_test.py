import torch
import torch.nn as nn

from projects.encoder.model import Encoder, EncoderConfig, Norm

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
    embeddings = 50368 * width + 512 * width
    attention = width * 3 * width + width * width
    feed_forward = width * inner + inner * width
    block = attention + feed_forward + 2 * width
    embedding_norm = final_norm = width
    missing_first_attention_norm = width
    assert block == 1_836_032
    counted = sum(weights.numel() for weights in Encoder(EncoderConfig()).parameters())
    assert counted == embeddings + embedding_norm + 19 * block - missing_first_attention_norm + final_norm == 60_935_680


def test_no_weight_in_the_model_is_a_bias():
    assert not [name for name, _ in Encoder(TINY).named_parameters() if "bias" in name]


def test_only_the_first_block_has_no_attention_norm():
    blocks = Encoder(TINY).blocks
    assert isinstance(blocks[0].attention_norm, nn.Identity)
    assert all(isinstance(block.attention_norm, Norm) for block in blocks[1:])
