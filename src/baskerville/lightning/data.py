"""Samplers that keep baskerville's seeded data order across GPUs."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class GlobalBatchSampler(Sampler):
    """Seeded batches of one dataset per step, sharded over ranks.

    Draws as ``dataset.MultiSampler._iter_seeded`` does, from
    ``np.random.default_rng([seed, epoch])``, but forms *global* batches of
    ``world_size * batch_size`` examples: per dataset (and upsampling repeat) a
    permutation truncated to a multiple of the global batch, all global batches
    shuffled, then a (shift, rc) augmentation per example. Rank r takes positions
    ``[r * batch_size, (r + 1) * batch_size)`` of each global batch, so all ranks
    see the same dataset (head) at the same step and with ``world_size == 1`` the
    batches equal MultiSampler's. Items are ``(idx, shift, rc)`` as MultiDataset
    expects.

    Mid-epoch resume: after ``resume(epoch, position)`` every ``iter`` for that epoch
    skips its first ``position`` global batches (Lightning may create the iterator
    more than once), until ``clear_resume()`` or a ``set_epoch`` to another epoch.
    ``len`` is always the full epoch.
    """

    def __init__(
        self,
        multi_dataset,
        batch_size: int,
        seed: int,
        world_size: int = 1,
        rank: int = 0,
        upsampling_rates=None,
        mode: str = "train",
        pass_epoch: bool = False,
    ):
        if seed is None:
            raise ValueError("GlobalBatchSampler needs a seed")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} outside world size {world_size}")
        self.multi_dataset = multi_dataset
        self.batch_size = batch_size
        self.seed = seed
        self.world_size = world_size
        self.rank = rank
        self.upsampling_rates = upsampling_rates or [1] * len(multi_dataset.datasets)
        self.mode = mode
        self.pass_epoch = bool(pass_epoch)
        self.epoch = 0
        self._resume = None  # (epoch, position)

    @property
    def global_batch_size(self) -> int:
        return self.world_size * self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if self._resume is not None and self._resume[0] != epoch:
            self._resume = None

    def resume(self, epoch: int, position: int) -> None:
        self._resume = (epoch, position)

    def clear_resume(self) -> None:
        self._resume = None

    def __len__(self) -> int:
        gb = self.global_batch_size
        return sum(
            (len(ds) // gb) * rate
            for ds, rate in zip(self.multi_dataset.datasets, self.upsampling_rates)
        )

    def global_batches(self, epoch: int):
        """All global batches of ``epoch``: lists of (idx, shift, rc)."""
        rng = np.random.default_rng([self.seed, epoch])
        train = self.mode == "train"
        gb = self.global_batch_size
        batches = []
        start = 0
        for ds, rate in zip(self.multi_dataset.datasets, self.upsampling_rates):
            n = len(ds)
            n_batched = n - n % gb
            for _ in range(rate):
                order = start + (rng.permutation(n) if train else np.arange(n))
                order = order[:n_batched]
                batches += [order[i : i + gb] for i in range(0, n_batched, gb)]
            start += n
        if train:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        out = []
        for batch in batches:
            shifts = (
                rng.integers(-1, 2, size=len(batch))
                if train
                else np.zeros(len(batch), int)
            )
            rcs = (
                rng.integers(0, 2, size=len(batch))
                if train
                else np.zeros(len(batch), int)
            )
            if self.pass_epoch:
                out.append(
                    [
                        (int(i), int(s), bool(r), int(epoch))
                        for i, s, r in zip(batch, shifts, rcs)
                    ]
                )
            else:
                out.append(
                    [(int(i), int(s), bool(r)) for i, s, r in zip(batch, shifts, rcs)]
                )
        return out

    def __iter__(self):
        # not a generator: the epoch and resume position are read now, when the
        # DataLoader creates its iterator (workers prefetch at that point)
        skip = 0
        if self._resume is not None and self._resume[0] == self.epoch:
            skip = self._resume[1]
        lo = self.rank * self.batch_size
        hi = lo + self.batch_size
        batches = [b[lo:hi] for b in self.global_batches(self.epoch)[skip:]]
        return iter(batches)


class ShardedEvalSampler(Sampler):
    """Contiguous, unpadded shard of ``range(n)`` for rank ``rank`` of ``world_size``.

    Unlike DistributedSampler, no example is repeated to even out the shards (a
    repeat would bias r / r2); shard sizes differ by at most one."""

    def __init__(self, n: int, world_size: int = 1, rank: int = 0):
        bounds = np.linspace(0, n, world_size + 1).round().astype(int)
        self.indices = list(range(bounds[rank], bounds[rank + 1]))

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)
