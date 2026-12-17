"""Direct auxiliary L_margin eQTL loss & monitor for SeqNN training (Track 4).

Computes the clipped-margin auxiliary loss on fine-mapped distal in-cCRE eQTL pairs
strictly on training folds (e.g. folds 2-9) while keeping validation (fold 1) and
test (fold 0) strictly untouched by training gradients:

    s_hat_p = f_{G,T}(y_avg(x_ALT)) - f_{G,T}(y_avg(x_REF))
    L_margin = mean_p clip(m - sign(y_p) * s_hat_p, min=0, max=c)

with default m = 0.01, c = 0.05 log2FC, strict float32 (autocast disabled, TF32 off),
eval-mode forward+backward (running BatchNorm stats, no dropout/DropPath), forward+RC
averaging, explicit REF/ALT placement on the stored major-allele genome, and
exon-summed target-gene RNA readout matching eqtl_eval_wg / step3_forward_score.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from baskerville import dna
from baskerville.eqtl_steer import (
    BASE,
    central_bounds,
    default_tissue_tracks,
    gene_info,
    readout_untransform,
    tissue_key,
)


@contextlib.contextmanager
def fp32_context(device_type: str, disable_tf32: bool = True):
    """Run in pure float32 (autocast disabled), optionally disabling TF32 for IEEE fp32."""
    prev_matmul = (
        torch.backends.cuda.matmul.allow_tf32 if (device_type == "cuda" and disable_tf32) else None
    )
    prev_cudnn = (
        torch.backends.cudnn.allow_tf32 if (device_type == "cuda" and disable_tf32) else None
    )
    if device_type == "cuda" and disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        if device_type == "cuda" and disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
            torch.backends.cudnn.allow_tf32 = prev_cudnn


# Backward-compatible alias
strict_fp32_context = fp32_context


@dataclasses.dataclass
class AuxPair:
    snp: str
    gene: str
    split: str
    exon_bins: np.ndarray  # int64, output bin indices inside central_bounds
    track_indices: np.ndarray  # int64, flattened across matched GTEx tissues
    track_weights: np.ndarray  # float64, 1 / (n_tissues * n_tracks_in_tissue)
    afc: float
    sign_y: float  # +1.0 or -1.0


@dataclasses.dataclass
class AuxUnit:
    local_idx: int  # index into the owning SeqDataset
    split: str
    window: int  # window index within split
    offset: int  # 0-based variant bp offset inside the stored sequence
    stored_is_ref: bool
    other_base: int  # 0..3 base index to substitute at offset
    pairs: list[AuxPair]


def _seq_from_dataset(ds, local_idx: int) -> torch.Tensor:
    """Read unaugmented one-hot (4, L) sequence from a SeqDataset."""
    item = ds[(local_idx, 0, False)] if ds.mode == "train" else ds[local_idx]
    return item.sequence


def _split_central_bounds(ds, min_context_bp: int) -> dict[str, pd.DataFrame]:
    """Per-split window metadata with central_bounds matching eqtl_eval_wg / step3_forward_score."""
    pool, L = ds.pool_width, ds.target_length
    seq_len = L * pool
    crop = int(getattr(ds, "data_crop_bp", 0)) - int(ds.extra_crop_bp or 0)
    global_to_local = {int(g): int(li) for li, g in enumerate(ds.seq_indexes)}

    out: dict[str, pd.DataFrame] = {}
    labels_all = ds.seqs_bed["label"].astype(str)
    present_splits = pd.unique(labels_all.iloc[ds.seq_indexes])
    for split in present_splits:
        g_idx = ds.seqs_bed.index[labels_all == split].to_numpy(np.int64)
        bed = ds.seqs_bed.iloc[g_idx].reset_index(drop=True).copy()
        bed["global_idx"] = g_idx
        bed["local_idx"] = [global_to_local.get(int(g), -1) for g in g_idx]
        bed["out_start"] = bed["start"].to_numpy(np.int64) + int(ds.bin_offset)
        bed["out_end"] = bed["out_start"].to_numpy(np.int64) + seq_len
        bed["in_start"] = bed["start"].to_numpy(np.int64) - crop
        lo, hi = central_bounds(
            bed["chrom"].to_numpy(),
            bed["out_start"].to_numpy(),
            bed["out_end"].to_numpy(),
            min_context=min_context_bp,
        )
        bed["lo"] = lo
        bed["hi"] = hi
        out[str(split)] = bed
    return out


def _build_units_for_dataset(
    ds,
    df: pd.DataFrame,
    segs: dict[str, pd.DataFrame],
    tracks: dict[str, list[int]],
    min_context_bp: int,
) -> tuple[list[AuxUnit], dict[str, int]]:
    """Convert filtered pair rows into AuxUnit objects aligned to `ds`."""
    pool, L = ds.pool_width, ds.target_length
    seq_len = L * pool
    half = pool // 2
    split_beds = _split_central_bounds(ds, min_context_bp)

    units: list[AuxUnit] = []
    n_pairs = 0
    n_stored_alt = 0
    n_mismatch = 0
    n_no_bins = 0
    n_no_tracks = 0

    for (split, wi), w_df in df.groupby(["split", "window"], sort=True):
        split = str(split)
        wi = int(wi)
        if split not in split_beds:
            raise ValueError(f"Split {split!r} not present in SeqDataset")
        bed = split_beds[split]
        w = bed.iloc[wi]
        local_idx = int(w["local_idx"])
        if local_idx < 0:
            raise ValueError(
                f"Window ({split}, {wi}) (global {int(w['global_idx'])}) is missing from ds.seq_indexes"
            )
        x_stored = _seq_from_dataset(ds, local_idx)
        out_start = int(w["out_start"])
        in_start = int(w["in_start"])
        blo = max(0, -(-(int(w["lo"]) - out_start - half) // pool))
        bhi = min(L, -(-(int(w["hi"]) - out_start - half) // pool))

        # Precompute exon bins for unique genes in this window
        gene_bins: dict[str, np.ndarray] = {}
        for gid in w_df["gene"].unique():
            g = segs.get(str(gid))
            if g is None:
                gene_bins[str(gid)] = np.zeros(0, dtype=np.int64)
                continue
            parts = [
                np.arange(
                    max(blo, (int(s) - out_start) // pool),
                    min(bhi, -(-(int(e) - out_start) // pool)),
                    dtype=np.int64,
                )
                for s, e in zip(g["start"], g["end"])
            ]
            gene_bins[str(gid)] = (
                np.unique(np.concatenate(parts))
                if parts
                else np.zeros(0, dtype=np.int64)
            )

        for (pos, refb, altb), vr in w_df.groupby(
            ["pos", "ref", "alt"], sort=True
        ):
            pos = int(pos)
            refb, altb = str(refb), str(altb)
            if refb not in BASE or altb not in BASE:
                n_mismatch += len(vr)
                continue
            i0 = pos - 1 - in_start
            if not (0 <= i0 < seq_len):
                n_mismatch += len(vr)
                continue
            if x_stored[BASE[refb], i0] == 1:
                stored_is_ref = True
                other_base = BASE[altb]
            elif x_stored[BASE[altb], i0] == 1:
                stored_is_ref = False
                other_base = BASE[refb]
                n_stored_alt += 1
            else:
                n_mismatch += len(vr)
                continue

            pairs: list[AuxPair] = []
            for r in vr.itertuples(index=False):
                gid = str(r.gene)
                ebins = gene_bins[gid]
                if len(ebins) == 0:
                    n_no_bins += 1
                    continue
                tissues = [t for t in str(r.tissues).split(",") if t]
                t_lists = [
                    tracks[tissue_key(t)]
                    for t in tissues
                    if tissue_key(t) in tracks
                ]
                if not t_lists:
                    n_no_tracks += 1
                    continue
                n_t = len(t_lists)
                ti_flat, tw_flat = [], []
                for tl in t_lists:
                    w_t = 1.0 / (n_t * len(tl))
                    for ti in tl:
                        ti_flat.append(int(ti))
                        tw_flat.append(w_t)
                afc = float(r.afc_mean)
                pairs.append(
                    AuxPair(
                        snp=str(r.snp),
                        gene=gid,
                        split=split,
                        exon_bins=ebins,
                        track_indices=np.asarray(ti_flat, dtype=np.int64),
                        track_weights=np.asarray(tw_flat, dtype=np.float64),
                        afc=afc,
                        sign_y=math.copysign(1.0, afc),
                    )
                )
            if pairs:
                units.append(
                    AuxUnit(
                        local_idx=local_idx,
                        split=split,
                        window=wi,
                        offset=i0,
                        stored_is_ref=stored_is_ref,
                        other_base=other_base,
                        pairs=pairs,
                    )
                )
                n_pairs += len(pairs)

    counts = {
        "units": len(units),
        "pairs": n_pairs,
        "stored_is_alt_units": n_stored_alt,
        "allele_mismatch_pairs": n_mismatch,
        "no_bins_pairs": n_no_bins,
        "no_tracks_pairs": n_no_tracks,
    }
    return units, counts


def compute_margin_loss(
    s_hat: torch.Tensor,
    sign_y: torch.Tensor,
    margin: float = 0.01,
    clip_max: float = 0.05,
) -> torch.Tensor:
    """Elementwise clipped margin loss: clip(margin - sign_y * s_hat, min=0, max=clip_max)."""
    return torch.clamp(margin - sign_y * s_hat, min=0.0, max=clip_max)


class EqtlAuxObjective:
    """Interleaved direct auxiliary L_margin eQTL trainer + strict read-only fold 1 monitor."""

    def __init__(
        self,
        train_ds,
        valid_ds,
        config: dict,
        device: torch.device | str = "cpu",
        tissue_tracks: dict[str, list[int]] | None = None,
    ):
        self.train_ds = train_ds
        self.valid_ds = valid_ds
        self.config = dict(config)
        self.device = torch.device(device)

        self.dataset_idx = int(config.get("dataset", 0))
        self.lam = float(config.get("lambda", 0.0))
        self.margin = float(config.get("margin", 0.01))
        self.clip_max = float(config.get("clip_max", 0.05))
        self.every_n_steps = int(config.get("every_n_steps", 20))
        self.pairs_per_step = int(config.get("pairs_per_step", 16))
        self.microbatch_units = int(config.get("microbatch_units", 1))
        self.eval_batch_seqs = int(config.get("eval_batch_seqs", 8))
        self.train_eval_subset = config.get("train_eval_subset", 1000)
        self.eval_before_train = bool(config.get("eval_before_train", True))
        self.rc = bool(config.get("rc", True))
        self.strict_fp32 = bool(config.get("strict_fp32", True))
        self.train_disable_tf32 = bool(config.get("train_disable_tf32", self.strict_fp32))
        self.eval_disable_tf32 = bool(config.get("eval_disable_tf32", self.strict_fp32))
        self.min_context_bp = int(config.get("min_context_bp", 196_608))
        self.seed = int(config.get("seed", 1))

        if self.margin <= 0 or self.clip_max <= self.margin:
            raise ValueError(
                f"Need 0 < margin < clip_max, got margin={self.margin}, clip_max={self.clip_max}"
            )
        if self.every_n_steps < 1 or self.pairs_per_step < 1 or self.microbatch_units < 1:
            raise ValueError(
                "every_n_steps, pairs_per_step, and microbatch_units must be >= 1"
            )
        if self.lam < 0:
            raise ValueError(f"eqtl_aux.lambda must be >= 0, got {self.lam}")

        self.train_splits = list(
            config.get("train_splits", [f"fold{i}" for i in range(2, 10)])
        )
        self.valid_splits = list(config.get("valid_splits", ["fold1"]))
        self.forbidden_splits = set(config.get("forbidden_splits", ["fold0"]))

        train_set = set(self.train_splits)
        valid_set = set(self.valid_splits)
        if train_set & valid_set:
            raise ValueError(
                f"Hygiene violation: train_splits and valid_splits overlap: {train_set & valid_set}"
            )
        if train_set & self.forbidden_splits:
            raise ValueError(
                f"Hygiene violation: train_splits intersects forbidden_splits: {train_set & self.forbidden_splits}"
            )
        if valid_set & self.forbidden_splits:
            raise ValueError(
                f"Hygiene violation: valid_splits intersects forbidden_splits: {valid_set & self.forbidden_splits}"
            )

        # Verify datasets themselves do not violate fold isolation
        tr_ds_splits = set(
            train_ds.seqs_bed.iloc[train_ds.seq_indexes]["label"].astype(str).unique()
        )
        va_ds_splits = set(
            valid_ds.seqs_bed.iloc[valid_ds.seq_indexes]["label"].astype(str).unique()
        )
        if tr_ds_splits & (valid_set | self.forbidden_splits):
            raise ValueError(
                f"Hygiene violation: train_ds contains valid/forbidden splits: "
                f"{tr_ds_splits & (valid_set | self.forbidden_splits)}"
            )
        if va_ds_splits & (train_set | self.forbidden_splits):
            raise ValueError(
                f"Hygiene violation: valid_ds contains train/forbidden splits: "
                f"{va_ds_splits & (train_set | self.forbidden_splits)}"
            )

        # Load & strictly validate pairs table
        pairs_tsv = config["pairs_tsv"]
        genes_bed = config["genes_bed"]
        df = pd.read_csv(pairs_tsv, sep="\t", dtype={"gene": str})
        df["split"] = df["split"].astype(str)
        if df["split"].isin(self.forbidden_splits).any():
            n_bad = int(df["split"].isin(self.forbidden_splits).sum())
            raise ValueError(
                f"HYGIENE VIOLATION: {pairs_tsv} contains {n_bad} rows in forbidden_splits {self.forbidden_splits}"
            )
        if "mixed_afc_sign" in df.columns:
            mixed = df["mixed_afc_sign"].astype(bool)
            df = df[~mixed].copy()
        df = df[
            np.isfinite(df["afc_mean"].to_numpy(np.float64))
            & (df["afc_mean"].to_numpy(np.float64) != 0.0)
        ].copy()

        train_df = df[df["split"].isin(train_set)].copy().reset_index(drop=True)
        valid_df = df[df["split"].isin(valid_set)].copy().reset_index(drop=True)

        assert not train_df["split"].isin(self.forbidden_splits | valid_set).any()
        assert not valid_df["split"].isin(self.forbidden_splits | train_set).any()
        if train_df.empty:
            raise ValueError(f"No training eQTL pairs found for splits {self.train_splits}")
        if valid_df.empty:
            raise ValueError(f"No validation eQTL pairs found for splits {self.valid_splits}")

        targets = train_ds.targets_df
        tracks = (
            default_tissue_tracks(targets)
            if tissue_tracks is None
            else {str(t): list(map(int, v)) for t, v in tissue_tracks.items()}
        )
        rows = targets.reset_index(drop=True)
        self.clip_soft = torch.tensor(
            rows["clip_soft"].fillna(np.inf).to_numpy(np.float64)
            if "clip_soft" in rows
            else np.full(len(rows), np.inf),
            dtype=torch.float64,
        )
        ss = (
            rows["sum_stat"].astype(str)
            if "sum_stat" in rows
            else pd.Series(["sum"] * len(rows))
        )
        self.sqrt = torch.tensor(ss.str.contains("_sqrt").to_numpy(), dtype=torch.bool)
        self.exp75 = torch.tensor(
            ss.str.contains("_exp75").to_numpy(), dtype=torch.bool
        )
        sp = getattr(train_ds, "strand_pair", None)
        if sp is None:
            sp = np.arange(len(rows), dtype=np.int64)
        self.strand_pair = torch.as_tensor(np.asarray(sp), dtype=torch.long)
        self.target_length = int(train_ds.target_length)

        _, segs = gene_info(genes_bed)
        self.train_units, self.train_counts = _build_units_for_dataset(
            train_ds, train_df, segs, tracks, self.min_context_bp
        )
        self.valid_units, self.valid_counts = _build_units_for_dataset(
            valid_ds, valid_df, segs, tracks, self.min_context_bp
        )
        if not self.train_units:
            raise ValueError(f"Zero scorable train eQTL units ({self.train_counts})")
        if not self.valid_units:
            raise ValueError(f"Zero scorable valid eQTL units ({self.valid_counts})")

        # Hard genomic window disjointness check between train and valid units
        tr_win_coords = {
            tuple(train_ds.seqs_bed.iloc[train_ds.seq_indexes[u.local_idx]][["chrom", "start", "end"]])
            for u in self.train_units
        }
        va_win_coords = {
            tuple(valid_ds.seqs_bed.iloc[valid_ds.seq_indexes[u.local_idx]][["chrom", "start", "end"]])
            for u in self.valid_units
        }
        if tr_win_coords & va_win_coords:
            raise ValueError(
                f"HYGIENE VIOLATION: {len(tr_win_coords & va_win_coords)} genomic windows overlap between train and valid eQTL units"
            )

        # Deterministic fixed train_eval subset for fast epoch-end train monitoring
        if self.train_eval_subset is not None and int(self.train_eval_subset) > 0:
            rng = np.random.default_rng(self.seed + 99991)
            perm = rng.permutation(len(self.train_units))
            sub, n_p = [], 0
            target_p = int(self.train_eval_subset)
            for idx in perm:
                u = self.train_units[int(idx)]
                sub.append(u)
                n_p += len(u.pairs)
                if n_p >= target_p:
                    break
            self.train_eval_units = sub
        else:
            self.train_eval_units = list(self.train_units)

        # Persistent sampler & training counters (saved in last.ckpt)
        self.pass_index = 0
        self.position = 0
        self.hg38_step = 0
        self.best_valid_l_margin = float("inf")
        self.best_valid_epoch = -1

    def to(self, device: torch.device | str) -> EqtlAuxObjective:
        self.device = torch.device(device)
        return self

    def state_dict(self) -> dict:
        return {
            "pass_index": self.pass_index,
            "position": self.position,
            "hg38_step": self.hg38_step,
            "best_valid_l_margin": self.best_valid_l_margin,
            "best_valid_epoch": self.best_valid_epoch,
        }

    def load_state_dict(self, state: dict) -> None:
        self.pass_index = int(state["pass_index"])
        self.position = int(state["position"])
        self.hg38_step = int(state["hg38_step"])
        self.best_valid_l_margin = float(state.get("best_valid_l_margin", float("inf")))
        self.best_valid_epoch = int(state.get("best_valid_epoch", -1))

    def should_step(self, di: int) -> bool:
        """Advance hg38 step counter when di == self.dataset_idx; True every M steps."""
        if di != self.dataset_idx:
            return False
        self.hg38_step += 1
        return self.hg38_step % self.every_n_steps == 0

    def sample_train_units(self) -> list[AuxUnit]:
        """Deterministically sample next training units holding >= pairs_per_step pairs."""
        out: list[AuxUnit] = []
        n_pairs = 0
        n_units = len(self.train_units)
        while n_pairs < self.pairs_per_step:
            order = np.random.default_rng([self.seed, self.pass_index]).permutation(
                n_units
            )
            if self.position >= n_units:
                self.pass_index += 1
                self.position = 0
                continue
            u = self.train_units[int(order[self.position])]
            self.position += 1
            out.append(u)
            n_pairs += len(u.pairs)
            if len(out) >= n_units:
                break
        return out

    def _ref_alt_seqs(self, ds, unit: AuxUnit) -> tuple[torch.Tensor, torch.Tensor]:
        x = _seq_from_dataset(ds, unit.local_idx)
        xs = x.clone()
        xs[:, unit.offset] = 0
        xs[unit.other_base, unit.offset] = 1
        return (x, xs) if unit.stored_is_ref else (xs, x)

    def _pair_score_from_cov(
        self,
        pair: AuxPair,
        cov_ref_f: torch.Tensor,
        cov_alt_f: torch.Tensor,
        cov_ref_r: torch.Tensor | None,
        cov_alt_r: torch.Tensor | None,
        cs: torch.Tensor,
        sq: torch.Tensor,
        e75: torch.Tensor,
        sp: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable scalar s_hat = f_{G,T}(y_avg(ALT)) - f_{G,T}(y_avg(REF)) in float64."""
        dev = cov_ref_f.device
        ti = torch.as_tensor(pair.track_indices, device=dev, dtype=torch.long)
        bi = torch.as_tensor(pair.exon_bins, device=dev, dtype=torch.long)
        wt = torch.as_tensor(pair.track_weights, device=dev, dtype=torch.float64)

        c_ref = cov_ref_f.index_select(0, ti).index_select(1, bi)
        c_alt = cov_alt_f.index_select(0, ti).index_select(1, bi)
        if cov_ref_r is not None and cov_alt_r is not None:
            ti_sp = sp.index_select(0, ti)
            bi_flip = (self.target_length - 1) - bi
            c_ref = 0.5 * (
                c_ref + cov_ref_r.index_select(0, ti_sp).index_select(1, bi_flip)
            )
            c_alt = 0.5 * (
                c_alt + cov_alt_r.index_select(0, ti_sp).index_select(1, bi_flip)
            )

        cs_t = cs.index_select(0, ti)
        sq_t = sq.index_select(0, ti)
        e75_t = e75.index_select(0, ti)

        u_ref = readout_untransform(c_ref.double(), cs_t, sq_t, e75_t).sum(dim=-1)
        u_alt = readout_untransform(c_alt.double(), cs_t, sq_t, e75_t).sum(dim=-1)
        rna_ref = (torch.log2(torch.clamp(u_ref, min=0.0) + 1.0) * wt).sum()
        rna_alt = (torch.log2(torch.clamp(u_alt, min=0.0) + 1.0) * wt).sum()
        return rna_alt - rna_ref

    def backward_step(
        self,
        model: torch.nn.Module,
        model_di=None,
        units: list[AuxUnit] | None = None,
        lam: float | None = None,
    ) -> dict[str, float]:
        """Accumulate grad_theta (lam * L_margin) into `model` parameters' .grad.

        Runs in eval() mode + strict fp32, restoring `model.training` on exit.
        """
        if units is None:
            units = self.sample_train_units()
        eff_lam = self.lam if lam is None else float(lam)
        total_pairs = sum(len(u.pairs) for u in units)
        if total_pairs == 0:
            return {
                "l_margin": 0.0,
                "sign_agree": float("nan"),
                "active_frac": 0.0,
                "sat_lo_frac": 0.0,
                "sat_hi_frac": 0.0,
                "n_pairs": 0,
                "n_units": 0,
            }

        dev = self.device
        cs = self.clip_soft.to(dev)
        sq = self.sqrt.to(dev)
        e75 = self.exp75.to(dev)
        sp = self.strand_pair.to(dev)

        was_training = model.training
        model.eval()

        loss_sum = 0.0
        sign_hits = 0
        active_cnt = 0
        sat_lo_cnt = 0
        sat_hi_cnt = 0

        try:
            with fp32_context(dev.type, disable_tf32=self.train_disable_tf32):
                for i in range(0, len(units), self.microbatch_units):
                    chunk = units[i : i + self.microbatch_units]
                    seqs = []
                    for u in chunk:
                        x_ref, x_alt = self._ref_alt_seqs(self.train_ds, u)
                        seqs.append(x_ref)
                        seqs.append(x_alt)
                        if self.rc:
                            seqs.append(dna.torch_rc(x_ref[None])[0])
                            seqs.append(dna.torch_rc(x_alt[None])[0])
                    x_batch = torch.stack(seqs, dim=0).to(
                        device=dev, dtype=torch.float32
                    )
                    stride = 4 if self.rc else 2
                    if eff_lam > 0.0:
                        cov = model(x_batch, self.dataset_idx, di=model_di).coverage.float()
                    else:
                        with torch.no_grad():
                            cov = model(
                                x_batch, self.dataset_idx, di=model_di
                            ).coverage.float()

                    s_list = []
                    sgn_list = []
                    for ui, u in enumerate(chunk):
                        base = ui * stride
                        cov_ref_f = cov[base]
                        cov_alt_f = cov[base + 1]
                        cov_ref_r = cov[base + 2] if self.rc else None
                        cov_alt_r = cov[base + 3] if self.rc else None
                        for p in u.pairs:
                            s_list.append(
                                self._pair_score_from_cov(
                                    p,
                                    cov_ref_f,
                                    cov_alt_f,
                                    cov_ref_r,
                                    cov_alt_r,
                                    cs,
                                    sq,
                                    e75,
                                    sp,
                                )
                            )
                            sgn_list.append(p.sign_y)

                    s_vec = torch.stack(s_list)
                    sgn_vec = torch.tensor(sgn_list, device=dev, dtype=torch.float64)
                    raw_margin = self.margin - sgn_vec * s_vec
                    loss_vec = compute_margin_loss(
                        s_vec, sgn_vec, margin=self.margin, clip_max=self.clip_max
                    )
                    if eff_lam > 0.0:
                        scaled = (eff_lam / float(total_pairs)) * loss_vec.sum()
                        scaled.backward()

                    with torch.no_grad():
                        loss_sum += float(loss_vec.sum().item())
                        sign_hits += int(((s_vec * sgn_vec) > 0).sum().item())
                        sat_lo_cnt += int((raw_margin <= 0.0).sum().item())
                        sat_hi_cnt += int((raw_margin >= self.clip_max).sum().item())
                        active_cnt += int(
                            ((raw_margin > 0.0) & (raw_margin < self.clip_max)).sum().item()
                        )
                    del x_batch, cov, s_vec, sgn_vec, raw_margin, loss_vec
        finally:
            model.train(was_training)

        return {
            "l_margin": loss_sum / float(total_pairs),
            "sign_agree": sign_hits / float(total_pairs),
            "active_frac": active_cnt / float(total_pairs),
            "sat_lo_frac": sat_lo_cnt / float(total_pairs),
            "sat_hi_frac": sat_hi_cnt / float(total_pairs),
            "n_pairs": total_pairs,
            "n_units": len(units),
        }

    def evaluate_units(
        self,
        model: torch.nn.Module,
        ds,
        units: list[AuxUnit],
        model_di=None,
        return_rows: bool = False,
    ) -> dict | tuple[dict, pd.DataFrame]:
        """Strict-fp32 eval-mode forward scoring of `units` (batched, deduplicating shared window seqs)."""
        t0 = time.time()
        dev = self.device
        cs = self.clip_soft.to(dev)
        sq = self.sqrt.to(dev)
        e75 = self.exp75.to(dev)
        sp = self.strand_pair.to(dev)

        was_training = model.training
        model.eval()

        # Group units by local_idx so multiple variants in one window share x_stored forward pass
        by_win: dict[int, list[AuxUnit]] = {}
        for u in units:
            by_win.setdefault(u.local_idx, []).append(u)
        win_ids = sorted(by_win.keys())

        scores: list[float] = []
        afcs: list[float] = []
        rows_out: list[dict] = []

        def predict_avg_batch(seq_list: list[torch.Tensor]) -> list[torch.Tensor]:
            outs: list[torch.Tensor] = []
            bs = self.eval_batch_seqs
            for k in range(0, len(seq_list), bs):
                xb = torch.stack(seq_list[k : k + bs], dim=0).to(
                    device=dev, dtype=torch.float32
                )
                cov_f = model(xb, self.dataset_idx, di=model_di).coverage.float()
                if self.rc:
                    cov_r = torch.flip(
                        model(
                            dna.torch_rc(xb), self.dataset_idx, di=model_di
                        ).coverage.float(),
                        [2],
                    )[:, sp, :]
                    y_avg = 0.5 * (cov_f + cov_r)
                else:
                    y_avg = cov_f
                for j in range(y_avg.shape[0]):
                    outs.append(y_avg[j])
            return outs

        win_chunk = 4
        try:
            with torch.no_grad(), fp32_context(
                dev.type, disable_tf32=self.eval_disable_tf32
            ):
                for ci in range(0, len(win_ids), win_chunk):
                    w_batch = win_ids[ci : ci + win_chunk]
                    seq_list: list[torch.Tensor] = []
                    meta = []
                    for li in w_batch:
                        x_stored = _seq_from_dataset(ds, li)
                        idx_stored = len(seq_list)
                        seq_list.append(x_stored)
                        u_meta = []
                        for u in by_win[li]:
                            x_other = x_stored.clone()
                            x_other[:, u.offset] = 0
                            x_other[u.other_base, u.offset] = 1
                            idx_other = len(seq_list)
                            seq_list.append(x_other)
                            u_meta.append((u, idx_other))
                        meta.append((idx_stored, u_meta))

                    preds = predict_avg_batch(seq_list)
                    for idx_stored, u_meta in meta:
                        y_stored = preds[idx_stored]
                        for u, idx_other in u_meta:
                            y_other = preds[idx_other]
                            y_ref, y_alt = (
                                (y_stored, y_other)
                                if u.stored_is_ref
                                else (y_other, y_stored)
                            )
                            for p in u.pairs:
                                sc = float(
                                    self._pair_score_from_cov(
                                        p,
                                        y_ref,
                                        y_alt,
                                        None,
                                        None,
                                        cs,
                                        sq,
                                        e75,
                                        sp,
                                    ).item()
                                )
                                scores.append(sc)
                                afcs.append(p.afc)
                                if return_rows:
                                    rows_out.append(
                                        {
                                            "snp": p.snp,
                                            "gene": p.gene,
                                            "split": p.split,
                                            "window": u.window,
                                            "afc_mean": p.afc,
                                            "s_hat": sc,
                                        }
                                    )
                    del preds, seq_list
        finally:
            model.train(was_training)

        s_np = np.asarray(scores, dtype=np.float64)
        y_np = np.asarray(afcs, dtype=np.float64)
        sgn_np = np.sign(y_np)
        raw_m = self.margin - sgn_np * s_np
        l_m = np.clip(raw_m, 0.0, self.clip_max)
        stats = {
            "n": int(len(s_np)),
            "l_margin": float(l_m.mean()) if len(s_np) else float("nan"),
            "sign_agree": float(np.mean(np.sign(s_np) == sgn_np))
            if len(s_np)
            else float("nan"),
            "spearman": float(spearmanr(s_np, y_np).statistic)
            if len(s_np) > 2
            else float("nan"),
            "med_abs_s": float(np.median(np.abs(s_np))) if len(s_np) else float("nan"),
            "rms_s": float(np.sqrt(np.mean(s_np**2))) if len(s_np) else float("nan"),
            "active_frac": float(np.mean((raw_m > 0.0) & (raw_m < self.clip_max)))
            if len(s_np)
            else float("nan"),
            "sat_lo_frac": float(np.mean(raw_m <= 0.0)) if len(s_np) else float("nan"),
            "sat_hi_frac": float(np.mean(raw_m >= self.clip_max))
            if len(s_np)
            else float("nan"),
            "eval_sec": float(time.time() - t0),
        }
        if return_rows:
            return stats, pd.DataFrame(rows_out)
        return stats

    def evaluate_train_and_valid(
        self, model: torch.nn.Module, model_di=None
    ) -> tuple[dict, dict]:
        tr_stats = self.evaluate_units(
            model, self.train_ds, self.train_eval_units, model_di=model_di
        )
        va_stats = self.evaluate_units(
            model, self.valid_ds, self.valid_units, model_di=model_di
        )
        return tr_stats, va_stats


def trunk_grad_norm(model: torch.nn.Module) -> float:
    """L2 norm of current .grad over trunk.* parameters."""
    sq = 0.0
    for name, p in model.named_parameters():
        if name.startswith("trunk.") and p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq)
