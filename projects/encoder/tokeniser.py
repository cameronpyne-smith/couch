import sys

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = ["[PAD]", "[CLS]", "[SEP]", "[MASK]"]

def article_texts(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["text"]):
        for text in batch.column("text").to_pylist():
            yield text

def sample_texts(paths, every, every_group=1):
    group_number = 0
    position = 0
    for path in paths:
        file = pq.ParquetFile(path)
        for group in range(file.metadata.num_row_groups):
            group_number += 1
            if (group_number - 1) % every_group != 0:
                continue
            for text in file.read_row_group(group, columns=["text"]).column("text").to_pylist():
                if position % every == 0:
                    yield text
                position += 1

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
    output, vocabulary_size, every_group, every = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    tokeniser = learn_vocabulary(sample_texts(sys.argv[5:], every, every_group), vocabulary_size)
    tokeniser.save(output)
