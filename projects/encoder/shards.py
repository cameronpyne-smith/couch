import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from projects.encoder.corpus import held_back_positions

SHARD_COUNT = 205
HELD_BACK = 2500
SEED = 0
FLUSH_TOKENS = 8_000_000


def hold_back(paths, held_back, seed, target):
    counts = [pq.ParquetFile(path).metadata.num_rows for path in paths]
    positions = held_back_positions(counts, held_back, seed)
    rows = []
    for path, chosen in zip(paths, positions):
        file, start = pq.ParquetFile(path), 0
        for group in range(file.metadata.num_row_groups):
            count = file.metadata.row_group(group).num_rows
            inside = sorted(position - start for position in chosen if start <= position < start + count)
            if inside:
                rows.extend(file.read_row_group(group, columns=["id", "text"]).take(inside).to_pylist())
            start += count
    pq.write_table(pa.Table.from_pylist(rows), target, compression="zstd")
    return positions


def kept_texts(path, skip=frozenset()):
    file, start = pq.ParquetFile(path), 0
    for group in range(file.metadata.num_row_groups):
        texts = file.read_row_group(group, columns=["text"]).column("text").to_pylist()
        yield [text for offset, text in enumerate(texts) if start + offset not in skip and text.strip()]
        start += len(texts)


class ShardWriter:
    def __init__(self, folder, shard_count, flush_tokens=FLUSH_TOKENS):
        self.paths = [Path(folder) / f"shard-{number:04d}.bin" for number in range(shard_count)]
        self.pending = [[] for _ in self.paths]
        self.pending_tokens = [0] * shard_count
        self.tokens = [0] * shard_count
        self.flush_tokens = flush_tokens

    def reset_to(self, tokens):
        self.tokens = list(tokens)
        for path, count in zip(self.paths, self.tokens):
            with open(path, "ab") as file:
                assert file.tell() >= count * 2, f"{path} is shorter than the progress file says"
                file.truncate(count * 2)

    def add(self, shard, ids):
        self.pending[shard].append(ids)
        self.pending_tokens[shard] += len(ids)
        if self.pending_tokens[shard] >= self.flush_tokens:
            self.flush(shard)

    def flush(self, shard):
        if self.pending[shard]:
            with open(self.paths[shard], "ab") as file:
                file.write(np.concatenate(self.pending[shard]).tobytes())
            self.tokens[shard] += self.pending_tokens[shard]
            self.pending[shard], self.pending_tokens[shard] = [], 0

    def flush_all(self):
        for shard in range(len(self.paths)):
            self.flush(shard)


def encode(sources, skips, out, tokeniser, shard_count=SHARD_COUNT, seed=SEED, stop_after=None, flush_tokens=FLUSH_TOKENS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"next": 0, "tokens": [0] * shard_count, "documents": []}
    writer = ShardWriter(out, shard_count, flush_tokens)
    writer.reset_to(progress["tokens"])
    separator = np.array([tokeniser.token_to_id("[SEP]")], dtype=np.uint16)
    for number in range(progress["next"], len(sources)):
        if stop_after is not None and number >= stop_after:
            return progress
        started, documents = time.time(), 0
        choose = random.Random(f"{seed}:{number}")
        for texts in kept_texts(sources[number], skips[number]):
            for encoding in tokeniser.encode_batch_fast(texts, add_special_tokens=False):
                writer.add(choose.randrange(shard_count), np.concatenate([np.array(encoding.ids, dtype=np.uint16), separator]))
            documents += len(texts)
        writer.flush_all()
        progress = {"next": number + 1, "tokens": writer.tokens, "documents": progress["documents"] + [documents]}
        progress_path.with_suffix(".tmp").write_text(json.dumps(progress))
        progress_path.with_suffix(".tmp").replace(progress_path)
        print(f"{number + 1}/{len(sources)} {Path(sources[number]).name} documents {documents} tokens so far {sum(writer.tokens)} seconds {time.time() - started:.0f}", flush=True)
    return progress


def main(wikipedia, web, out, vocabulary):
    wikipedia_files = sorted(Path(wikipedia).glob("train-*.parquet"))
    web_files = sorted(Path(web).glob("*.parquet"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    web_skips = hold_back(web_files, HELD_BACK, SEED, out / "held-back-web.parquet")
    sources = wikipedia_files + web_files
    skips = [frozenset()] * len(wikipedia_files) + [frozenset(skip) for skip in web_skips]
    progress = encode(sources, skips, out, Tokenizer.from_file(vocabulary))
    meta = {
        "seed": SEED,
        "shards": SHARD_COUNT,
        "dtype": "uint16",
        "separator": "[SEP] after every document",
        "vocabulary sha256": hashlib.sha256(Path(vocabulary).read_bytes()).hexdigest(),
        "tokens": sum(progress["tokens"]),
        "tokens per shard": progress["tokens"],
        "documents": sum(progress["documents"]),
        "documents per source": dict(zip([path.name for path in sources], progress["documents"])),
        "web documents held back": HELD_BACK,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("tokens", meta["tokens"], "documents", meta["documents"])


if __name__ == "__main__":
    main(*sys.argv[1:5])
