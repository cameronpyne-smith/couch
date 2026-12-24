from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from projects.encoder.shards import encode, hold_back
from projects.encoder.tokeniser import learn_vocabulary

WORDS = ["the", "cat", "sat", "on", "a", "mat", "and", "ate", "hat"]
TOKENISER = learn_vocabulary([" ".join(WORDS)] * 20, 300)
SEPARATOR = TOKENISER.token_to_id("[SEP]")


def write_sources(folder, file_count=3, rows=40):
    paths, texts = [], []
    for number in range(file_count):
        file_texts = [f"{WORDS[row % 9]} {WORDS[number]} {row} {number}" for row in range(rows)]
        paths.append(folder / f"{number}.parquet")
        pq.write_table(pa.Table.from_pylist([{"id": f"{number}-{row}", "text": text} for row, text in enumerate(file_texts)]), paths[-1], row_group_size=7)
        texts.append(file_texts)
    return paths, texts


def decoded(folder):
    documents = []
    for path in sorted(folder.glob("shard-*.bin")):
        ids = np.fromfile(path, dtype=np.uint16)
        ends = np.flatnonzero(ids == SEPARATOR)
        assert len(ids) == 0 or ends[-1] == len(ids) - 1
        documents.append([TOKENISER.decode(part.tolist()) for part in np.split(ids, ends + 1)[:-1]])
    return documents


def no_skips(paths):
    return [frozenset()] * len(paths)


def test_every_document_lands_in_exactly_one_shard_and_decodes_back(tmp_path):
    paths, texts = write_sources(tmp_path)
    progress = encode(paths, no_skips(paths), tmp_path / "out", TOKENISER, shard_count=4, flush_tokens=50)
    shards = decoded(tmp_path / "out")
    assert Counter(text for shard in shards for text in shard) == Counter(text for file_texts in texts for text in file_texts)
    assert all(len(shard) > 0 for shard in shards)
    assert progress["documents"] == [40, 40, 40]
    assert progress["tokens"] == [path.stat().st_size // 2 for path in sorted((tmp_path / "out").glob("shard-*.bin"))]


def test_the_same_seed_gives_the_same_shards_and_another_seed_does_not(tmp_path):
    paths, _ = write_sources(tmp_path)
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        encode(paths, no_skips(paths), tmp_path / name, TOKENISER, shard_count=4, seed=seed)
    assert decoded(tmp_path / "a") == decoded(tmp_path / "b")
    assert decoded(tmp_path / "a") != decoded(tmp_path / "c")


def test_empty_documents_and_skipped_positions_are_left_out(tmp_path):
    path = tmp_path / "0.parquet"
    pq.write_table(pa.Table.from_pylist([{"text": text} for text in ["the cat", "  ", "a mat", "the hat", ""]]), path, row_group_size=2)
    encode([path], [frozenset({2})], tmp_path / "out", TOKENISER, shard_count=1)
    assert decoded(tmp_path / "out") == [["the cat", "the hat"]]


def test_a_run_stopped_part_way_and_damaged_resumes_to_the_same_bytes(tmp_path):
    paths, _ = write_sources(tmp_path)
    encode(paths, no_skips(paths), tmp_path / "straight", TOKENISER, shard_count=4)
    encode(paths, no_skips(paths), tmp_path / "resumed", TOKENISER, shard_count=4, stop_after=1)
    with open(tmp_path / "resumed" / "shard-0002.bin", "ab") as file:
        file.write(b"half a write that never reached the progress file")
    encode(paths, no_skips(paths), tmp_path / "resumed", TOKENISER, shard_count=4)
    for number in range(4):
        name = f"shard-{number:04d}.bin"
        assert (tmp_path / "resumed" / name).read_bytes() == (tmp_path / "straight" / name).read_bytes()


def test_hold_back_writes_the_chosen_rows_and_returns_their_positions_per_file(tmp_path):
    paths, texts = write_sources(tmp_path)
    positions = hold_back(paths, 10, 0, tmp_path / "held.parquet")
    held = pq.read_table(tmp_path / "held.parquet").column("text").to_pylist()
    assert sum(len(chosen) for chosen in positions) == 10
    assert sorted(held) == sorted(texts[number][position] for number, chosen in enumerate(positions) for position in chosen)
