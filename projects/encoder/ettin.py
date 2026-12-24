import re

import torch

from projects.encoder.model import Encoder, EncoderConfig, MaskedLanguageModel

ETTIN_68M = EncoderConfig(vocabulary_size=50368, width=512, layers=19, heads=8, inner_width=768, rotary_theta=160_000.0, local_window=64, global_every=3)

PARTS = {
    "attn_norm.weight": "attention_norm.gain",
    "attn.Wqkv.weight": "attention.qkv_projection.weight",
    "attn.Wo.weight": "attention.output_projection.weight",
    "mlp_norm.weight": "feed_forward_norm.gain",
    "mlp.Wi.weight": "feed_forward.expand.weight",
    "mlp.Wo.weight": "feed_forward.project_back.weight",
}

WHOLE = {
    "embeddings.tok_embeddings.weight": "token_embedding.weight",
    "embeddings.norm.weight": "embedding_norm.gain",
    "final_norm.weight": "final_norm.gain",
}


def our_name(library_name):
    if library_name in WHOLE:
        return WHOLE[library_name]
    layer, part = re.fullmatch(r"layers\.(\d+)\.(.+)", library_name).groups()
    return f"blocks.{layer}.{PARTS[part]}"


def from_library_weights(library_weights, config=ETTIN_68M):
    encoder = Encoder(config)
    encoder.load_state_dict({our_name(name): weights for name, weights in library_weights.items()})
    return encoder


HEAD = {"head.dense.weight": "head.dense.weight", "head.norm.weight": "head.norm.gain", "decoder.bias": "head.bias"}


def masked_model_from_library_weights(library_weights, config=ETTIN_68M):
    assert torch.equal(library_weights["decoder.weight"], library_weights["model.embeddings.tok_embeddings.weight"])
    ours = {}
    for name, weights in library_weights.items():
        if name.startswith("model."):
            ours["encoder." + our_name(name.removeprefix("model."))] = weights
        elif name in HEAD:
            ours[HEAD[name]] = weights
    model = MaskedLanguageModel(config)
    model.load_state_dict(ours)
    return model
