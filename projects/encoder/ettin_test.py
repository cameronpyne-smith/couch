import pytest
import torch
from dataclasses import replace
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from projects.encoder.ettin import ETTIN_68M, from_library_weights, masked_model_from_library_weights, our_name
from projects.encoder.model import within_window

MODEL = "jhu-clsp/ettin-encoder-68m"
LONG = " ".join(f"Sentence number {number} says something slightly different from the one before it." for number in range(30))


@pytest.fixture(scope="module")
def library():
    return AutoModel.from_pretrained(MODEL).eval()


@pytest.fixture(scope="module")
def tokeniser():
    return AutoTokenizer.from_pretrained(MODEL)


def test_library_names_map_to_ours():
    assert our_name("embeddings.tok_embeddings.weight") == "token_embedding.weight"
    assert our_name("layers.0.attn.Wqkv.weight") == "blocks.0.attention.qkv_projection.weight"
    assert our_name("layers.18.mlp.Wo.weight") == "blocks.18.feed_forward.project_back.weight"
    assert our_name("layers.1.attn_norm.weight") == "blocks.1.attention_norm.gain"


def test_the_window_lets_a_token_see_only_tokens_within_that_many_places():
    seen = within_window(6, 2)
    assert seen[3].tolist() == [False, True, True, True, True, True]
    assert seen[0].tolist() == [True, True, True, False, False, False]


def test_every_library_weight_is_used_and_none_of_ours_is_left_unset(library):
    encoder = from_library_weights(library.state_dict())
    assert sum(weights.numel() for weights in encoder.parameters()) == sum(weights.numel() for weights in library.parameters()) == 68_144_640


def test_a_short_sentence_gets_the_same_vectors_as_the_library(library, tokeniser):
    encoder = from_library_weights(library.state_dict()).eval()
    batch = tokeniser(["The cat sat on the mat."], return_tensors="pt")
    with torch.no_grad():
        ours = encoder(batch["input_ids"], batch["attention_mask"].bool())
        theirs = library(**batch).last_hidden_state
    assert torch.allclose(ours, theirs, atol=1e-3)


def test_a_long_text_matches_the_library_only_with_the_local_window(library, tokeniser):
    batch = tokeniser([LONG], return_tensors="pt")
    assert batch["input_ids"].shape[1] > 300
    keep = batch["attention_mask"].bool()
    with torch.no_grad():
        theirs = library(**batch).last_hidden_state
        ours = from_library_weights(library.state_dict()).eval()(batch["input_ids"], keep)
        all_global = from_library_weights(library.state_dict(), replace(ETTIN_68M, local_window=None)).eval()(batch["input_ids"], keep)
        one_wider = from_library_weights(library.state_dict(), replace(ETTIN_68M, local_window=65)).eval()(batch["input_ids"], keep)
    assert torch.allclose(ours, theirs, atol=1e-3, rtol=1e-3)
    assert (all_global - theirs).abs().max() > 10
    assert (one_wider - theirs).abs().max() > 1


def test_a_padded_batch_matches_the_library_on_the_real_tokens(library, tokeniser):
    encoder = from_library_weights(library.state_dict()).eval()
    batch = tokeniser(["The cat sat on the mat.", "A much longer sentence follows, so the first one is padded out to its length."], padding=True, return_tensors="pt")
    keep = batch["attention_mask"].bool()
    with torch.no_grad():
        ours = encoder(batch["input_ids"], keep)
        theirs = library(**batch).last_hidden_state
    assert not keep.all()
    assert torch.allclose(ours[keep], theirs[keep], atol=1e-3)


def test_the_prediction_head_gives_the_library_scores_and_fills_an_obvious_gap(tokeniser):
    library = AutoModelForMaskedLM.from_pretrained(MODEL).eval()
    model = masked_model_from_library_weights(library.state_dict()).eval()
    batch = tokeniser(["The capital of France is [MASK]."], return_tensors="pt")
    with torch.no_grad():
        ours = model.scores(batch["input_ids"], batch["attention_mask"].bool())
        theirs = library(**batch).logits
    assert torch.allclose(ours, theirs, atol=1e-2, rtol=1e-3)
    gap = (batch["input_ids"][0] == tokeniser.mask_token_id).nonzero().item()
    assert tokeniser.decode(ours[0, gap].argmax()).strip() == "Paris"
    labels = torch.full_like(batch["input_ids"], -100)
    labels[0, gap] = tokeniser.encode(" Paris", add_special_tokens=False)[0]
    assert model(batch["input_ids"], batch["attention_mask"].bool(), labels) < 1.0
