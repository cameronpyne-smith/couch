import json

import torch
import torch.nn as nn

from projects.ordo_enrich.data import TAGS
from projects.ordo_enrich.predict import evaluate
from projects.ordo_enrich.train import train
from tokeniser import BytePairTokeniser


def row(words, tags, recur_kind=""):
    return {"words": words, "tags": tags, "recur_kind": recur_kind, "difficulty": "low", "priority": "normal", "minutes": 20}


ROWS = [
    row(["pay", "sam", "by", "friday"], ["O", "O", "due", "due"]),
    row(["call", "the", "vet", "tomorrow"], ["O", "O", "O", "due"]),
    row(["every", "monday", "water", "plants"], ["recur", "recur", "O", "O"], "every"),
    row(["from", "june", "start", "running"], ["start", "start", "O", "O"]),
    row(["book", "the", "dentist"], ["O", "O", "O"]),
    row(["water", "plants", "every", "friday"], ["O", "O", "recur", "recur"], "every"),
    row(["pay", "the", "vet", "by", "monday"], ["O", "O", "O", "due", "due"]),
    row(["call", "sam", "tomorrow"], ["O", "O", "due"]),
]


class Answering(nn.Module):
    def __init__(self, tags_by_id, classes):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.tags_by_id = tags_by_id
        self.classes = classes

    def forward(self, ids, keep):
        tag_logits = torch.zeros(*ids.shape, len(TAGS))
        for position in keep.nonzero().tolist():
            tag_logits[position[0], position[1], self.tags_by_id[ids[tuple(position)].item()]] = 9.0
        return tag_logits, {name: torch.eye(3)[torch.full((len(ids),), pick)] for name, pick in self.classes.items()}


def answering(tokeniser, rows, classes, wrong=()):
    tags_by_id = {}
    for sentence in rows:
        for word, tag in zip(sentence["words"], sentence["tags"]):
            for token in tokeniser.encode_word(word):
                tags_by_id[token] = TAGS.index("O" if word in wrong else tag)
    return Answering(tags_by_id, classes)


def test_a_model_that_tags_every_token_right_scores_every_sentence_right():
    rows = ROWS[:2]
    tokeniser = BytePairTokeniser([" ".join(r["words"]) for r in rows], 5)
    scores = evaluate(answering(tokeniser, rows, {"difficulty": 0, "priority": 0}), tokeniser, rows)
    assert scores["sentences"] == 1.0 and scores["words"] == 1.0
    assert scores["difficulty"] == 1.0 and scores["priority"] == 0.0


def test_one_wrong_word_fails_its_sentence_but_only_that_word():
    rows = ROWS[:2]
    tokeniser = BytePairTokeniser([" ".join(r["words"]) for r in rows], 5)
    scores = evaluate(answering(tokeniser, rows, {"difficulty": 0}, wrong=("friday",)), tokeniser, rows)
    assert scores["sentences"] == 0.5
    assert scores["words"] == 7 / 8


def test_a_class_with_no_labels_is_left_out_of_the_scores():
    rows = [{**ROWS[0], "difficulty": None}]
    tokeniser = BytePairTokeniser([" ".join(r["words"]) for r in rows], 5)
    assert "difficulty" not in evaluate(answering(tokeniser, rows, {"difficulty": 0}), tokeniser, rows)


def test_evaluating_leaves_the_model_in_training_mode():
    tokeniser = BytePairTokeniser([" ".join(r["words"]) for r in ROWS], 5)
    model = answering(tokeniser, ROWS, {"difficulty": 0})
    evaluate(model, tokeniser, ROWS)
    assert model.training


def test_training_learns_a_small_set_and_writes_a_checkpoint_and_history(tmp_path):
    for name in ("train", "val", "hard"):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    model, tokeniser, directory = train(tmp_path, tmp_path / "runs", merges=20, max_steps=150, batch_size=8, learning_rate=3e-3, warm_up_steps=10, eval_interval=50, layers=2, heads=2, width=32, block_size=32, dropout=0.0)
    history = json.loads((directory / "history.json").read_text())
    assert history["steps"][-1]["tag_loss"] < history["steps"][0]["tag_loss"] / 4
    assert history["final"]["val"]["sentences"] == 1.0
    assert "hard" in history["final"] and "free-dev" not in history["final"]
    checkpoint = torch.load(directory / "checkpoint.pt", weights_only=False)
    assert checkpoint["merges"] == tokeniser.merges and checkpoint["step"] == history["final"]["best_step"]
