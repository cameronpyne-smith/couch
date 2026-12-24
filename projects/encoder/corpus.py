import json
import random
import re
import sys
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TAIL_HEADINGS = {"References", "External links"}
HEADING_LENGTH = 40
SENTENCE_ENDS = (".", "!", "?", '"', ")", ":", ";", ",")
HELD_BACK = 2500
SEED = 0


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace(" ", " ")
    lines = [line.rstrip() for line in text.split("\n")]
    for index, line in enumerate(lines):
        if line.strip() in TAIL_HEADINGS:
            lines = lines[:index]
            break
    paragraphs = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip().split("\n\n")
    while len(paragraphs) > 1 and is_bare_heading(paragraphs[-1]):
        paragraphs.pop()
    return "\n\n".join(paragraphs)


def is_bare_heading(paragraph: str) -> bool:
    return "\n" not in paragraph and len(paragraph) < HEADING_LENGTH and not paragraph.endswith(SENTENCE_ENDS)


def held_back_positions(counts: list[int], held_back: int, seed: int) -> list[set[int]]:
    chosen = random.Random(seed).sample(range(sum(counts)), held_back)
    positions, start = [], 0
    for count in counts:
        positions.append({index - start for index in chosen if start <= index < start + count})
        start += count
    return positions


SCHEMA = pa.schema([("id", pa.string()), ("title", pa.string()), ("text", pa.string())])


def clean_file(job):
    source, target, held = job
    back, position = [], 0
    stats = {"articles": 0, "dropped as empty": 0, "characters before": 0, "characters after": 0, "tail cut": 0}
    with pq.ParquetWriter(target, SCHEMA, compression="zstd") as writer:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=2000, columns=["id", "title", "text"]):
            kept = []
            for row in batch.to_pylist():
                text = clean(row["text"])
                stats["articles"] += 1
                stats["characters before"] += len(row["text"])
                stats["characters after"] += len(text)
                stats["tail cut"] += any(line.strip() in TAIL_HEADINGS for line in row["text"].split("\n"))
                if not text:
                    stats["dropped as empty"] += 1
                else:
                    (back if position in held else kept).append({"id": row["id"], "title": row["title"], "text": text})
                position += 1
            writer.write_table(pa.Table.from_pylist(kept, schema=SCHEMA))
    return back, stats


def main(raw: Path, out: Path, workers: int):
    sources = sorted(raw.glob("*.parquet"))
    counts = [pq.ParquetFile(source).metadata.num_rows for source in sources]
    held = held_back_positions(counts, HELD_BACK, SEED)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(source, out / source.name, positions) for source, positions in zip(sources, held)]
    totals, back = {}, []
    with Pool(workers) as pool:
        for rows, stats in pool.imap(clean_file, jobs):
            back.extend(rows)
            for key, value in stats.items():
                totals[key] = totals.get(key, 0) + value
    pq.write_table(pa.Table.from_pylist(back, schema=SCHEMA), out / "held-back.parquet", compression="zstd")
    totals["held back"] = len(back)
    totals["files"] = len(sources)
    (out / "stats.json").write_text(json.dumps(totals, indent=1))
    print(json.dumps(totals, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
