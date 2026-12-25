from dataclasses import asdict

import pytest
import torch

from projects.encoder.benchmark import encode_batch
from projects.encoder.glue import build_model, tokeniser_for, weights_to_carry
from projects.encoder.model import EncoderConfig, MaskedLanguageModel
from projects.encoder.ours import export, is_ours, load_config, load_encoder, load_tokeniser
from projects.encoder.tokeniser import learn_vocabulary

TINY = EncoderConfig(vocabulary_size=300, width=32, layers=4, heads=4, inner_width=48, local_window=2)
TEXTS = ["the cat sat on the mat", "a dog ran in the park", "the cat and the dog are friends"] * 20


@pytest.fixture
def exported(tmp_path):
    torch.manual_seed(0)
    model = MaskedLanguageModel(TINY)
    torch.save({"model": model.state_dict(), "config": asdict(TINY), "step": 7}, tmp_path / "checkpoint.pt")
    learn_vocabulary(TEXTS, TINY.vocabulary_size).save(str(tmp_path / "source.json"))
    export(tmp_path / "checkpoint.pt", tmp_path / "source.json", tmp_path / "model")
    return model, tmp_path / "model"


def test_an_exported_folder_is_recognised_and_a_library_name_is_not(exported):
    assert is_ours(exported[1])
    assert not is_ours("jhu-clsp/ettin-encoder-68m")


def test_the_exported_config_is_the_one_trained(exported):
    assert load_config(exported[1]) == TINY


def test_the_loaded_encoder_gives_the_trained_encoders_vectors(exported):
    model, folder = exported
    ids = torch.randint(4, TINY.vocabulary_size, (2, 9))
    mask = torch.tensor([[1] * 9, [1] * 5 + [0] * 4])
    ours = load_encoder(folder).eval()(input_ids=ids, attention_mask=mask).last_hidden_state
    assert torch.equal(ours, model.encoder.eval()(ids, mask.bool()))


def test_the_export_leaves_out_the_prediction_head(exported):
    names = torch.load(exported[1] / "encoder.pt").keys()
    assert set(names) == set(exported[0].encoder.state_dict().keys())


def test_the_tokeniser_wraps_one_sentence_and_a_pair_as_in_pretraining(exported):
    tokeniser = load_tokeniser(exported[1])
    one = tokeniser("the cat")["input_ids"]
    pair = tokeniser("the cat", "a dog")["input_ids"]
    assert (one[0], one[-1]) == (1, 2)
    assert (pair[0], pair[-1], pair.count(2)) == (1, 2, 2)
    assert tokeniser.decode(one, skip_special_tokens=True).strip() == "the cat"


def test_a_batch_is_padded_with_the_pad_token_and_masked(exported):
    rows = [{"sentence": "the cat", "label": 0}, {"sentence": "the cat and the dog are friends", "label": 1}]
    ids, mask, labels = encode_batch(tokeniser_for(exported[1]), rows)
    assert ids.shape == mask.shape
    assert (ids[mask == 0] == 0).all() and (ids[mask == 1] != 0).all()
    assert mask[0].sum() < mask[1].sum()
    assert labels.tolist() == [0, 1]


def test_long_text_is_cut_to_the_yardsticks_length(exported):
    ids, _, _ = encode_batch(tokeniser_for(exported[1]), [{"sentence": "the cat " * 400, "label": 0}])
    assert ids.shape[1] == 256
    assert (ids[0, 0], ids[0, -1]) == (1, 2)


def test_the_yardstick_builds_a_classifier_on_our_encoder(exported):
    model, folder = exported
    classifier = build_model(folder, 3, "first").eval()
    rows = [{"sentence": "the cat", "label": 0}, {"sentence": "a dog ran in the park", "label": 1}]
    ids, mask, _ = encode_batch(tokeniser_for(folder), rows)
    outputs = classifier(ids, mask)
    assert outputs.shape == (2, 3)
    first = model.encoder.eval()(ids, mask.bool())[:, 0]
    assert torch.allclose(outputs, classifier.head(first))


def test_padding_does_not_change_a_sentences_output(exported):
    classifier = build_model(exported[1], 2, "first").eval()
    tokeniser = tokeniser_for(exported[1])
    alone, _, _ = encode_batch(tokeniser, [{"sentence": "the cat", "label": 0}])
    ids, mask, _ = encode_batch(tokeniser, [{"sentence": "the cat", "label": 0}, {"sentence": "the cat and the dog are friends", "label": 0}])
    assert torch.allclose(classifier(alone, torch.ones_like(alone))[0], classifier(ids, mask)[0], atol=1e-5)


def test_weights_carried_from_one_task_load_into_the_next(exported, tmp_path):
    model = build_model(exported[1], 3, "first")
    with torch.no_grad():
        model.encoder.encoder.final_norm.gain.add_(1.0)
    torch.save(weights_to_carry(model, "first"), tmp_path / "carried.pt")
    other = build_model(exported[1], 1, "first", tmp_path / "carried.pt")
    assert torch.equal(other.encoder.encoder.final_norm.gain, model.encoder.encoder.final_norm.gain)
    assert other.head.out_features == 1


def test_the_pooled_head_is_refused_for_our_encoder(exported):
    with pytest.raises(AssertionError):
        build_model(exported[1], 2, "pooled")
