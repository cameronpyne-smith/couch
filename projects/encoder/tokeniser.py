import itertools
import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = ["[PAD]", "[CLS]", "[SEP]", "[MASK]"]

def article_texts(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["text"]):
        for text in batch.column("text").to_pylist():
            yield text

def sample_texts(paths, every):
    texts = itertools.chain.from_iterable(article_texts(path) for path in paths)
    for position, text in enumerate(texts):
        if position % every == 0:
            yield text

def learn_vocabulary(texts, vocabulary_size, special_tokens=SPECIAL_TOKENS) -> Tokenizer:
    tokeniser = Tokenizer(models.BPE())
    tokeniser.normalizer = normalizers.NFC()
    tokeniser.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokeniser.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocabulary_size, special_tokens=special_tokens, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokeniser.train_from_iterator(texts, trainer)
    tokeniser.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[(token, tokeniser.token_to_id(token)) for token in ("[CLS]", "[SEP]")],
    )
    return tokeniser

if __name__ == "__main__":
    tokeniser = learn_vocabulary(article_texts(sys.argv[1]), int(sys.argv[2]))
    tokeniser.save(sys.argv[3])
