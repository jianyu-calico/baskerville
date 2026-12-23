"""Per-gene stochastic local promoter input dropout with assay-selective loss masking.

During training (``mode == "train"``), for each genomic window in the configured dataset:
1. Query all intervals from ``tss_bed`` whose expanded interval overlaps the input sequence
   window ``[seq_start, seq_start + seq_length)``. For 1-bp TSS rows ``(start, start + 1)``,
   the expanded interval is ``[max(0, start - radius_bp), start + radius_bp)`` (exact width
   ``2 * radius_bp``). For wider rows ``(start, end)``, it is
   ``[max(0, start - radius_bp), end + radius_bp)``.
2. Draw deterministic per-``(seed, epoch, seq_index, gene)`` Bernoulli(``p_gene``)
   indicators using a fresh local ``np.random.default_rng``, independent of worker count,
   persistent workers, DDP rank sharding, and resume checkpoints.
3. Fill the masked DNA bases in ``seq_indexes`` with ``N`` (index ``seq_depth``, which
   encodes to all-zeros ``[0, 0, 0, 0]`` in one-hot representation) prior to ``shift``
   and reverse-complement augmentation.
4. Compute the exact boolean output-bin mask ``prom_mask_bins`` of shape ``(target_length,)``
   identifying every output bin overlapping at least one promoter-masked base after
   ``shift`` (and flipped identically with ``targets`` under ``ex_rc``).
5. During loss calculation, zero out effective bin weights for ``prom_mask_bins`` on
   tracks belonging to ``mask_loss_groups`` (e.g. ``dnase``, ``atac``, ``chip``, ``cage``),
   leaving RNA/RNA3' tracks 100% active and keeping fixed normalizers untouched.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

# Domain-separation tag so promoter dropout RNG never collides with sampler RNG
PROMOTER_DROPOUT_RNG_TAG = 0x50524F4D  # "PROM"


@dataclasses.dataclass
class PromoterDropout:
    """Per-gene local promoter input dropout applied in ``SeqDataset.__getitem__``."""

    p_gene: float
    radius_bp: int
    fill: str
    seed: int
    tss_bed: str
    # chrom -> (sorted lo, hi, prefix_max_hi) as int64 arrays
    intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    num_intervals: int

    @classmethod
    def from_bed(
        cls,
        tss_bed: str | Path,
        p_gene: float,
        radius_bp: int = 5000,
        fill: str = "N",
        seed: int = 0,
    ) -> PromoterDropout:
        p_gene = float(p_gene)
        if not (0.0 <= p_gene <= 1.0):
            raise ValueError(f"promoter_dropout.p_gene must be in [0, 1], got {p_gene}")
        radius_bp = int(radius_bp)
        if radius_bp < 0:
            raise ValueError(
                f"promoter_dropout.radius_bp must be >= 0, got {radius_bp}"
            )
        if fill != "N":
            raise ValueError(f"promoter_dropout.fill must be 'N', got {fill!r}")

        bed = pd.read_csv(
            tss_bed,
            sep="\t",
            header=None,
            usecols=[0, 1, 2],
            names=["chrom", "start", "end"],
            dtype={"chrom": str, "start": np.int64, "end": np.int64},
            comment="#",
        )
        if len(bed) == 0:
            raise ValueError(f"promoter_dropout.tss_bed {tss_bed} is empty")
        if (bed["end"] <= bed["start"]).any():
            raise ValueError(
                f"promoter_dropout.tss_bed {tss_bed} has empty or negative intervals"
            )

        is_point = (bed["end"] - bed["start"]) == 1
        lo = np.maximum(0, bed["start"].to_numpy(np.int64) - radius_bp)
        hi = np.where(is_point, bed["start"].to_numpy(np.int64), bed["end"].to_numpy(np.int64)) + radius_bp
        bed = pd.DataFrame({"chrom": bed["chrom"], "lo": lo, "hi": hi})

        intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for chrom, sub in bed.groupby("chrom", sort=False):
            sub = sub.sort_values(["lo", "hi"], kind="mergesort")
            s = sub["lo"].to_numpy(np.int64)
            e = sub["hi"].to_numpy(np.int64)
            pmax = np.maximum.accumulate(e)
            intervals[str(chrom)] = (s, e, pmax)

        return cls(
            p_gene=p_gene,
            radius_bp=radius_bp,
            fill=fill,
            seed=int(seed),
            tss_bed=str(tss_bed),
            intervals=intervals,
            num_intervals=int(len(bed)),
        )

    def overlapping(self, chrom: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic sorted ``(lo, hi)`` of all expanded intervals overlapping ``[start, end)``."""
        entry = self.intervals.get(str(chrom))
        if entry is None:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        lo, hi, pmax = entry
        right = int(np.searchsorted(lo, end, side="left"))
        if right == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        left = int(np.searchsorted(pmax[:right], start, side="right"))
        if left >= right:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        cand_lo = lo[left:right]
        cand_hi = hi[left:right]
        hit = cand_hi > start
        return cand_lo[hit], cand_hi[hit]

    def apply(
        self,
        seq_indexes: np.ndarray,
        *,
        chrom: str,
        seq_start: int,
        seq_length: int,
        bin_start: int,
        target_length: int,
        pool_width: int,
        seq_depth: int,
        shift: int,
        seq_index: int,
        epoch: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mask a Bernoulli(p_gene) subset of overlapping promoters in ``seq_indexes``.

        Returns:
            ``(masked_seq_indexes, prom_mask_bins)`` where ``masked_seq_indexes`` has
            masked bases set to ``seq_depth`` (pre-shift, pre-RC) and ``prom_mask_bins``
            is a boolean ``(target_length,)`` array marking every output bin that
            overlaps at least one promoter-masked base *after* applying ``shift``
            (pre-RC; caller flips along with targets when ``ex_rc`` is True).
        """
        prom_mask_bins = np.zeros(target_length, dtype=bool)
        if self.p_gene <= 0.0:
            return seq_indexes, prom_mask_bins

        cand_lo, cand_hi = self.overlapping(chrom, seq_start, seq_start + seq_length)
        if len(cand_lo) == 0:
            return seq_indexes, prom_mask_bins

        ep = 0 if epoch is None else int(epoch)
        rng = np.random.default_rng(
            [self.seed, PROMOTER_DROPOUT_RNG_TAG, ep, int(seq_index)]
        )
        keep = rng.random(len(cand_lo)) < self.p_gene
        if not keep.any():
            return seq_indexes, prom_mask_bins

        seq_out = np.array(seq_indexes, copy=True)
        bin_in_seq = bin_start - seq_start
        for a, b in zip(cand_lo[keep], cand_hi[keep]):
            s_seq = max(0, int(a) - seq_start)
            e_seq = min(seq_length, int(b) - seq_start)
            if s_seq >= e_seq:
                continue
            seq_out[s_seq:e_seq] = seq_depth
            # Exact post-shift coordinates inside [0, seq_length) matching dna.seqi_shift
            s_sh = max(0, s_seq + shift)
            e_sh = min(seq_length, e_seq + shift)
            if s_sh >= e_sh:
                continue
            b0 = max(0, (s_sh - bin_in_seq) // pool_width)
            b1 = min(target_length, (e_sh - bin_in_seq + pool_width - 1) // pool_width)
            if b0 < b1:
                prom_mask_bins[b0:b1] = True

        return seq_out, prom_mask_bins


def dropout_dataset(config: dict | None, num_datasets: int) -> int | None:
    """Dataset index that ``promoter_dropout`` applies to, or None if disabled/p_gene==0."""
    config = config or {}
    if not config:
        return None
    p_gene = float(config.get("p_gene", 0.0))
    if not (0.0 <= p_gene <= 1.0):
        raise ValueError(f"promoter_dropout.p_gene must be in [0, 1], got {p_gene}")
    if "tss_bed" not in config or not config["tss_bed"]:
        raise ValueError("promoter_dropout requires 'tss_bed'")
    di = config.get("dataset")
    if di is None:
        if num_datasets > 1:
            raise ValueError(
                "promoter_dropout with several data directories needs "
                "promoter_dropout.dataset, the index of the data directory the "
                "tss_bed coordinates belong to"
            )
        di = 0
    if isinstance(di, bool) or not isinstance(di, int) or not 0 <= di < num_datasets:
        raise ValueError(
            f"promoter_dropout.dataset {di!r} is not a data directory index "
            f"(0..{num_datasets - 1})"
        )
    if p_gene == 0.0:
        return None
    return di


def build_promoter_dropout(
    config: dict | None, seed: int | None = None
) -> PromoterDropout | None:
    """Validate config and build ``PromoterDropout``, or return None when disabled/p_gene==0."""
    config = config or {}
    if not config:
        return None
    p_gene = float(config.get("p_gene", 0.0))
    radius_bp = int(config.get("radius_bp", 5000))
    fill = config.get("fill", "N")
    tss_bed = config.get("tss_bed")
    if not tss_bed:
        raise ValueError("promoter_dropout requires 'tss_bed'")
    pd_seed = config.get("seed", seed)
    if pd_seed is None:
        pd_seed = 0
    # Always validate BED and parameters even if p_gene == 0
    obj = PromoterDropout.from_bed(
        tss_bed=tss_bed,
        p_gene=p_gene,
        radius_bp=radius_bp,
        fill=fill,
        seed=int(pd_seed),
    )
    if p_gene == 0.0:
        return None
    return obj


def masked_track_mask(
    targets_df: pd.DataFrame,
    mask_loss_groups: list[str] | tuple[str, ...],
    *,
    group_by: str = "assay",
    strand_pair=None,
) -> np.ndarray:
    """Float32 (T,) mask with 1.0 on tracks in ``mask_loss_groups`` and 0.0 elsewhere."""
    if group_by not in targets_df.columns:
        raise ValueError(
            f"targets table has no {group_by!r} column for promoter_dropout.mask_loss_groups"
        )
    col = targets_df[group_by].astype(str)
    present = set(col)
    wanted = [str(g) for g in mask_loss_groups]
    unknown = sorted(set(wanted) - present)
    if unknown:
        raise ValueError(
            f"promoter_dropout.mask_loss_groups contains unknown {group_by} values "
            f"{unknown}; available: {sorted(present)}"
        )
    mask = col.isin(set(wanted)).to_numpy(dtype=np.float32)
    if strand_pair is not None:
        sp = np.asarray(strand_pair)
        split = np.flatnonzero(mask != mask[sp])
        if len(split):
            raise ValueError(
                f"promoter_dropout: strand partners have mismatched loss mask at tracks {split[:10].tolist()}"
            )
    return mask
