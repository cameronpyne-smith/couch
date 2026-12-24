import random
from pathlib import Path

import numpy as np
import torch

CLS_ID = 1


def shard_paths(folder):
    return sorted(Path(folder).glob("shard-*.bin"))


def window_starts(token_count, body, generator):
    offset = int(torch.randint(body, (1,), generator=generator))
    starts = offset + body * torch.arange((token_count - offset) // body)
    return starts[torch.randperm(len(starts), generator=generator)]


def batch_at(tokens, starts, length, cls_id=CLS_ID):
    body = length - 1
    positions = starts.numpy()[:, None] + np.arange(body)[None, :]
    ids = torch.full((len(starts), length), cls_id, dtype=torch.long)
    ids[:, 1:] = torch.from_numpy(tokens[positions].astype(np.int64))
    return ids


def shard_order(shard_count, seed, pass_number):
    order = list(range(shard_count))
    random.Random(f"{seed}:{pass_number}").shuffle(order)
    return order


def shard_batches(tokens, batch_size, length, seed, pass_number, shard_number, first_batch=0, cls_id=CLS_ID):
    generator = torch.Generator().manual_seed((seed * 1_000_000 + pass_number) * 1_000 + shard_number)
    starts = window_starts(len(tokens), length - 1, generator)
    for batch_number in range(first_batch, len(starts) // batch_size):
        yield batch_number, batch_at(tokens, starts[batch_number * batch_size : (batch_number + 1) * batch_size], length, cls_id)


def batches(folder, batch_size, length, seed=0, pass_number=0, first_shard=0, first_batch=0, cls_id=CLS_ID):
    paths = shard_paths(folder)
    while True:
        order = shard_order(len(paths), seed, pass_number)
        for place in range(first_shard, len(order)):
            tokens = np.fromfile(paths[order[place]], dtype=np.uint16)
            for batch_number, ids in shard_batches(tokens, batch_size, length, seed, pass_number, order[place], first_batch, cls_id):
                yield {"pass": pass_number, "shard": place, "batch": batch_number}, ids
            first_batch = 0
        pass_number, first_shard = pass_number + 1, 0
