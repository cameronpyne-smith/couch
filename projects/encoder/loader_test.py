import itertools

import numpy as np
import torch

from projects.encoder.loader import batch_at, batches, shard_batches, shard_order, window_starts


def write_shards(folder, count=3, tokens=1000):
    for number in range(count):
        (np.arange(tokens, dtype=np.uint16) + 10_000 * (number + 1)).tofile(folder / f"shard-{number:04d}.bin")


def test_every_row_is_cls_followed_by_an_unbroken_run_from_the_shard():
    tokens = np.arange(500, 1500, dtype=np.uint16)
    ids = batch_at(tokens, torch.tensor([0, 37, 990]), length=10, cls_id=1)
    assert ids.shape == (3, 10) and ids.dtype == torch.long
    assert ids[:, 0].tolist() == [1, 1, 1]
    assert ids[1, 1:].tolist() == list(range(537, 546))
    assert ids[2, -1] == 1498


def test_one_pass_over_a_shard_uses_no_token_twice_and_misses_less_than_one_window_and_one_batch():
    tokens = np.arange(1000, dtype=np.uint16) + 5
    seen = torch.cat([ids[:, 1:].flatten() for _, ids in shard_batches(tokens, batch_size=4, length=10, seed=0, pass_number=0, shard_number=0)])
    assert len(seen) == len(seen.unique())
    assert len(tokens) - len(seen) < 2 * 9 + 4 * 9


def test_windows_come_in_a_shuffled_order_set_by_the_generator():
    first = window_starts(1000, 9, torch.Generator().manual_seed(0))
    again = window_starts(1000, 9, torch.Generator().manual_seed(0))
    other = window_starts(1000, 9, torch.Generator().manual_seed(1))
    assert torch.equal(first, again) and not torch.equal(first, other)
    assert not torch.equal(first, first.sort().values)
    assert int(first.max()) + 9 <= 1000


def test_each_pass_visits_every_shard_once_in_its_own_order():
    assert sorted(shard_order(20, 0, 0)) == list(range(20))
    assert shard_order(20, 0, 0) == shard_order(20, 0, 0)
    assert shard_order(20, 0, 0) != shard_order(20, 0, 1) != shard_order(20, 1, 0)


def test_batches_run_through_all_shards_then_start_the_next_pass(tmp_path):
    write_shards(tmp_path)
    stream = list(itertools.islice(batches(tmp_path, batch_size=4, length=10), 27 * 3 + 1))
    assert [where["shard"] for where, _ in stream[:27]] == [0] * 27
    assert {int(ids[0, 1]) // 10_000 for _, ids in stream[:81]} == {1, 2, 3}
    assert stream[80][0]["pass"] == 0 and stream[81][0] == {"pass": 1, "shard": 0, "batch": 0}


def test_resuming_from_a_recorded_place_gives_the_same_batches_as_never_stopping(tmp_path):
    write_shards(tmp_path)
    stream = list(itertools.islice(batches(tmp_path, batch_size=4, length=10, seed=3), 60))
    where, _ = stream[40]
    resumed = list(itertools.islice(batches(tmp_path, 4, 10, seed=3, pass_number=where["pass"], first_shard=where["shard"], first_batch=where["batch"]), 20))
    assert [place for place, _ in resumed] == [place for place, _ in stream[40:]]
    assert all(torch.equal(ours, theirs) for (_, ours), (_, theirs) in zip(resumed, stream[40:]))
