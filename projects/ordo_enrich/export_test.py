import json

import torch
from safetensors.torch import load_file

from projects.ordo_enrich.export import export, load, scores
from projects.ordo_enrich.train import train
from projects.ordo_enrich.train_test import ROWS


def trained(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("train", "val"):
        (data / f"{name}.jsonl").write_text("\n".join(json.dumps({**row, "task": " ".join(row["words"])}) for row in ROWS) + "\n")
    _, _, directory = train(data, tmp_path / "run", merges=20, max_steps=2, batch_size=4, eval_interval=2, layers=1, heads=2, width=16, block_size=32)
    return directory / "checkpoint.pt", data / "val.jsonl"


def test_the_exported_weights_are_the_weights_of_the_checkpoint(tmp_path):
    checkpoint, _ = trained(tmp_path)
    export(checkpoint, tmp_path / "out")
    model, _, _ = load(checkpoint)
    written = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert set(written) == set(model.state_dict())
    assert all(torch.equal(written[name], value) for name, value in model.state_dict().items())


def test_the_exported_tokeniser_and_shape_rebuild_the_same_encoding(tmp_path):
    checkpoint, _ = trained(tmp_path)
    export(checkpoint, tmp_path / "out")
    _, tokeniser, _ = load(checkpoint)
    described = json.loads((tmp_path / "out" / "config.json").read_text())
    assert described["tokens"] == tokeniser.tokens
    assert [tuple(pair) for pair in described["merges"]] == tokeniser.merges
    assert (described["layers"], described["heads"], described["width"], described["block_size"]) == (1, 2, 16, 32)
    assert described["tags"] == ["O", "due", "start", "recur"]


def test_each_example_has_one_row_of_tag_scores_per_token(tmp_path):
    checkpoint, examples = trained(tmp_path)
    export(checkpoint, tmp_path / "out", examples, count=3)
    rows = [json.loads(line) for line in (tmp_path / "out" / "parity.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert all(len(row["tags"]) == len(row["ids"]) and len(row["tags"][0]) == 4 for row in rows)
    model, tokeniser, _ = load(checkpoint)
    assert rows[0] == scores(model, tokeniser, rows[0]["task"])


def test_only_the_chosen_sentence_answers_are_exported(tmp_path):
    checkpoint, examples = trained(tmp_path)
    export(checkpoint, tmp_path / "out", examples, count=2, classes=["recur_kind"])
    written = load_file(str(tmp_path / "out" / "model.safetensors"))
    model, _, _ = load(checkpoint)
    assert {name for name in written if name.startswith("class_heads.")} == {"class_heads.recur_kind.weight", "class_heads.recur_kind.bias"}
    assert {name for name in model.state_dict() if not name.startswith("class_heads.")} <= set(written)
    assert list(json.loads((tmp_path / "out" / "config.json").read_text())["classes"]) == ["recur_kind"]
    rows = [json.loads(line) for line in (tmp_path / "out" / "parity.jsonl").read_text().splitlines()]
    assert all(list(row["classes"]) == ["recur_kind"] for row in rows)
