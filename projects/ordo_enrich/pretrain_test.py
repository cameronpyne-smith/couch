import json

import torch

from model import ModelConfig
from projects.ordo_enrich.data import hidden_inputs
from projects.ordo_enrich.loss import IGNORE
from projects.ordo_enrich.model import Enricher
from projects.ordo_enrich.pretrain import encoder_state, evaluate, hidden_token_loss, packed, padded, pretrain, sentences_of, weighted_word_counts
from projects.ordo_enrich.train import CLASS_SIZES, load_encoder, train
from projects.ordo_enrich.train_test import ROWS
from tokeniser import BytePairTokeniser

SENTENCES = ["pay sam on friday", "pay tax by friday", "pay the vet friday", "call sam by friday", "call the vet", "pay sam"]


def write_text(directory):
    directory.mkdir()
    (directory / "a.txt").write_text("\n".join(SENTENCES * 4) + "\n")
    (directory / "b.txt").write_text("\n".join(["water the plants on monday", "water the plants every friday", "call the vet on monday"] * 4) + "\n")
    return [directory / "a.txt", directory / "b.txt"]


def small_model(vocab_size):
    torch.manual_seed(0)
    return Enricher(ModelConfig(vocab_size=vocab_size, block_size=16, n_layer=1, n_head=2, n_embedding_dimension=16, dropout=0.0), CLASS_SIZES)


def test_only_chosen_real_tokens_become_targets():
    torch.manual_seed(0)
    ids = torch.randint(2, 50, (40, 12))
    keep = torch.ones(40, 12, dtype=torch.bool)
    keep[:, 9:] = False
    inputs, targets = hidden_inputs(ids, keep, 0.5, 50)
    chosen = targets != IGNORE
    assert not chosen[:, 9:].any()
    assert (targets[chosen] == ids[chosen]).all()
    assert (inputs[~chosen] == ids[~chosen]).all()
    assert 0.4 < chosen[:, :9].float().mean() < 0.6


def test_most_chosen_tokens_are_replaced_by_the_unknown_token_and_some_are_left_or_swapped():
    torch.manual_seed(0)
    ids = torch.full((200, 20), 7)
    inputs, targets = hidden_inputs(ids, torch.ones(200, 20, dtype=torch.bool), 1.0, 50)
    unknown = (inputs == BytePairTokeniser.UNKNOWN).float().mean()
    unchanged = (inputs == 7).float().mean()
    assert 0.75 < unknown < 0.85
    assert 0.07 < unchanged < 0.14
    assert 0.05 < 1 - unknown - unchanged < 0.13
    assert BytePairTokeniser.PAD not in inputs


def test_a_small_source_with_a_large_share_weighs_as_much_as_a_large_one():
    counts = weighted_word_counts([["tom tom tom tom tom tom tom tom"], ["bins"]], [0.5, 0.5], 10)
    assert counts[tuple(" tom")] == counts[tuple(" bins")]


def test_only_the_most_common_words_build_the_tokeniser():
    counts = weighted_word_counts([["pay pay pay sam sam vet"]], [1.0], 2)
    assert set(counts) == {tuple(" pay"), tuple(" sam")}


def test_packed_sentences_come_back_as_they_went_in():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    source = packed(SENTENCES, tokeniser, 16)
    assert [tokeniser.decode(ids.tolist()) for ids in sentences_of(source, range(len(SENTENCES)))] == SENTENCES


def test_a_sentence_longer_than_the_block_is_left_out():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    assert len(packed(SENTENCES + ["pay " * 40], tokeniser, 16)["starts"]) == len(SENTENCES)


def test_the_loss_counts_only_hidden_tokens():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    model = small_model(tokeniser.vocab_size)
    ids, keep = padded(sentences_of(packed(SENTENCES, tokeniser, 16), range(4)), "cpu")
    targets = torch.full_like(ids, IGNORE)
    targets[0, 1] = ids[0, 1]
    one = hidden_token_loss(model, ids, keep, targets)
    logits = model.token_logits(model.encode(ids, keep))[0, 1]
    assert torch.allclose(one, -torch.log_softmax(logits, dim=-1)[ids[0, 1]], atol=1e-5)


def test_the_held_out_loss_is_the_same_each_time_it_is_measured():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    model = small_model(tokeniser.vocab_size)
    source = packed(SENTENCES, tokeniser, 16)
    assert evaluate(model, source, 0.5, tokeniser.vocab_size, "cpu") == evaluate(model, source, 0.5, tokeniser.vocab_size, "cpu")


def test_the_saved_encoder_leaves_out_the_tag_and_class_heads():
    names = encoder_state(small_model(20))
    assert "token_embedding.weight" in names
    assert not any(name.startswith(("tag_head", "class_heads")) for name in names)


def test_pretraining_lowers_the_loss_on_held_out_sentences(tmp_path):
    _, _, directory = pretrain(write_text(tmp_path / "text"), [0.5, 0.5], tmp_path / "run", merges=20, max_steps=300, batch_size=16, learning_rate=3e-3, warm_up_steps=10, eval_interval=300, layers=1, heads=2, width=32, block_size=48, dropout=0.0, held_out=4)
    history = json.loads((directory / "history.json").read_text())
    assert history[-1]["a"] < history[0]["a"] - 1.0


def test_training_can_start_from_a_pretrained_encoder(tmp_path):
    pretrained, tokeniser, directory = pretrain(write_text(tmp_path / "text"), [0.5, 0.5], tmp_path / "run", merges=20, max_steps=5, batch_size=8, eval_interval=5, layers=1, heads=2, width=32, block_size=48, dropout=0.0, held_out=4)
    start = torch.load(directory / "checkpoint.pt", weights_only=False)
    model = Enricher(ModelConfig(**start["config"]), CLASS_SIZES)
    load_encoder(model, start["state"])
    assert torch.equal(model.token_embedding.weight, pretrained.token_embedding.weight)
    assert torch.equal(model.blocks[0].mlp.state_dict()[next(iter(model.blocks[0].mlp.state_dict()))], pretrained.blocks[0].mlp.state_dict()[next(iter(pretrained.blocks[0].mlp.state_dict()))])

    data = tmp_path / "data"
    data.mkdir()
    for name in ("train", "val"):
        (data / f"{name}.jsonl").write_text("\n".join(json.dumps(row) for row in ROWS) + "\n")
    trained, used, _ = train(data, tmp_path / "tagger", max_steps=2, batch_size=4, eval_interval=2, start_from=directory / "checkpoint.pt")
    assert used.tokens == tokeniser.tokens
    assert trained.token_embedding.weight.shape == pretrained.token_embedding.weight.shape
