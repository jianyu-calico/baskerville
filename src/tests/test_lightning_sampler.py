"""GlobalBatchSampler / ShardedEvalSampler: baskerville's seeded order, sharded."""

import numpy as np
import pytest

from baskerville.dataset import MultiDataset, MultiSampler
from baskerville.lightning.data import GlobalBatchSampler, ShardedEvalSampler


class Toy:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


def multi(*sizes):
    return MultiDataset([Toy(n) for n in sizes])


@pytest.mark.parametrize(
    "sizes,rates,batch",
    [
        ((37,), None, 2),
        ((37, 23), None, 2),
        ((37, 23), [1, 3], 4),
        ((10, 5, 8), None, 3),
    ],
)
@pytest.mark.parametrize("epoch", [0, 3])
def test_one_rank_equals_multisampler(sizes, rates, batch, epoch):
    md = multi(*sizes)
    ref = MultiSampler(md, batch, upsampling_rates=rates, mode="train", seed=11)
    ref.set_epoch(epoch)
    ours = GlobalBatchSampler(md, batch, seed=11, upsampling_rates=rates)
    ours.set_epoch(epoch)
    assert list(ours) == list(ref)
    assert len(ours) == len(ref)


def dataset_of(md, idx):
    return int(np.searchsorted(md.cumulative_lengths, idx, side="right"))


@pytest.mark.parametrize("world", [2, 4])
def test_shards_partition_each_global_batch(world):
    md = multi(41, 29)
    b = 2
    samplers = [
        GlobalBatchSampler(md, b, seed=5, world_size=world, rank=r)
        for r in range(world)
    ]
    for s in samplers:
        s.set_epoch(2)
    per_rank = [list(s) for s in samplers]
    assert len({len(x) for x in per_rank}) == 1
    assert len(per_rank[0]) == len(samplers[0])
    global_batches = samplers[0].global_batches(2)
    seen = set()
    for step, gb in enumerate(global_batches):
        parts = [per_rank[r][step] for r in range(world)]
        assert [item for part in parts for item in part] == gb  # union, in order
        assert all(len(p) == b for p in parts)
        assert len({dataset_of(md, i) for i, _, _ in gb}) == 1  # one head per step
        seen.update(i for i, _, _ in gb)
    # each epoch: every example at most once, all but < world*b per dataset used
    assert len(seen) == sum(len(gb) for gb in global_batches)
    assert len(seen) >= 41 + 29 - 2 * (world * b - 1)


def test_order_depends_on_seed_and_epoch_only():
    md = multi(30)
    a = GlobalBatchSampler(md, 2, seed=1, world_size=2, rank=1)
    b = GlobalBatchSampler(md, 2, seed=1, world_size=2, rank=1)
    a.set_epoch(4)
    b.set_epoch(4)
    assert list(a) == list(b) == list(a)  # repeated passes repeat the epoch
    b.set_epoch(5)
    assert list(a) != list(b)
    c = GlobalBatchSampler(md, 2, seed=2, world_size=2, rank=1)
    c.set_epoch(4)
    assert list(a) != list(c)


def test_resume_skips_every_pass_of_its_epoch_until_cleared():
    md = multi(30, 14)
    s = GlobalBatchSampler(md, 2, seed=3, world_size=2, rank=0)
    s.set_epoch(1)
    full = list(s)
    s.resume(1, 4)
    assert list(s) == full[4:]
    assert list(s) == full[4:]  # Lightning may create the iterator twice
    assert len(s) == len(full)
    s.clear_resume()
    assert list(s) == full
    s.resume(1, 4)
    s.set_epoch(2)  # another epoch: the skip is dropped
    s.set_epoch(1)
    assert list(s) == full
    s.resume(0, 4)  # resume for another epoch than the current one: ignored
    assert list(s) == full


def test_seed_required():
    with pytest.raises(ValueError):
        GlobalBatchSampler(multi(4), 2, seed=None)


@pytest.mark.parametrize("n,world", [(10, 1), (10, 3), (7, 4), (3, 4)])
def test_eval_shards_partition_without_padding(n, world):
    shards = [list(ShardedEvalSampler(n, world, r)) for r in range(world)]
    assert [i for s in shards for i in s] == list(range(n))
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
