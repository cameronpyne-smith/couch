import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from projects.encoder.model import Encoder, EncoderConfig

WEIGHTS, VOCABULARY, CONFIG = "encoder.pt", "vocabulary.json", "config.json"


def export(checkpoint, vocabulary, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location="cpu")
    prefix = "encoder."
    weights = {name[len(prefix) :]: value for name, value in state["model"].items() if name.startswith(prefix)}
    Encoder(EncoderConfig(**state["config"])).load_state_dict(weights)
    torch.save(weights, folder / WEIGHTS)
    shutil.copyfile(vocabulary, folder / VOCABULARY)
    (folder / CONFIG).write_text(json.dumps({**state["config"], "step": state["step"]}, indent=2))


def is_ours(model_name):
    return (Path(model_name) / WEIGHTS).exists()


def load_config(folder):
    details = json.loads((Path(folder) / CONFIG).read_text())
    details.pop("step", None)
    return EncoderConfig(**details)


def load_tokeniser(folder):
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_file(str(Path(folder) / VOCABULARY)),
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_input_names=["input_ids", "attention_mask"],
    )


class LibraryShaped(torch.nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.encoder = Encoder(config)
        self.config = SimpleNamespace(hidden_size=config.width, **asdict(config))

    def forward(self, input_ids, attention_mask):
        vectors = self.encoder(input_ids, attention_mask.bool())
        return SimpleNamespace(last_hidden_state=vectors)


def load_encoder(folder):
    model = LibraryShaped(load_config(folder))
    model.encoder.load_state_dict(torch.load(Path(folder) / WEIGHTS, map_location="cpu"))
    return model


if __name__ == "__main__":
    export(*sys.argv[1:4])
