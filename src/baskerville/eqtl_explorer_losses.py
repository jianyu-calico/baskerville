"""Leak-free auxiliary training losses for GTEx eQTL misprediction prototypes.

Implements two modular, strictly training-fold-only interventions:
1. GeneExonLoss: exact differentiable E022 untransformed gene-exon log2(sum + 1)
   abundance MSE + within-group cross-tissue deviation MSE over human RNA groups
   (gtex, encode-rna, smart), handling reverse-complement augmentation exactly.
2. OnlineEnsembleDistill: zero-leakage online multi-teacher denoised target
   distillation on augmented training batches, with optional synthetic active-peak
   perturbation (ISM-Delta) Jacobian distillation matching both long-range gene-exon
   log2FC deltas and local chromatin deltas (using zero variant databases).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import pandas as pd
import torch

from baskerville import seqnn


def _untransform_e022_tracks(
    cov: torch.Tensor,
    clip_soft: torch.Tensor,
    is_sqrt: torch.Tensor,
    is_exp75: torch.Tensor,
) -> torch.Tensor:
    """Smooth differentiable E022 inverse transform in float32.

    Args:
        cov: (T_sub, M) coverage tensor (non-negative).
        clip_soft: (T_sub, 1) float32 tensor (or None if no clip_soft).
        is_sqrt: (T_sub, 1) bool tensor for *_sqrt tracks.
        is_exp75: (T_sub, 1) bool tensor for *_exp75 tracks.
    """
    z = cov.float().clamp(min=0.0)
    if clip_soft is not None:
        z_unclip = clip_soft - 1.0 + (z - clip_soft + 1.0) ** 2
        z = torch.where(z > clip_soft, z_unclip, z)
    if is_sqrt.any():
        z_sq = -1.0 + (z + 1.0) ** 2
        z = torch.where(is_sqrt, z_sq, z)
    if is_exp75.any():
        z_e75 = -1.0 + (z + 1.0) ** (4.0 / 3.0)
        z = torch.where(is_exp75, z_e75, z)
    return z


class GeneExonIndex:
    """Pre-indexed GENCODE exon bins per human training window (strictly train split).

    Stores compact (unique_union_bins_fwd, sparse_indicator_matrix_U_by_G) for each
    training window's `seq_index` so gene-exon summation is a tiny dense matmul.
    """

    def __init__(
        self,
        train_ds,
        genes_bed: str,
        rna_groups: list[str] | tuple[str, ...] = ("gtex", "encode-rna", "smart"),
        min_exon_bins: int = 1,
        device: torch.device | str = "cpu",
    ):
        if train_ds.seqs_bed is None or train_ds.seq_indexes is None:
            raise ValueError("GeneExonIndex requires train_ds.seqs_bed and seq_indexes")
        if not os.path.exists(genes_bed):
            raise FileNotFoundError(f"genes_bed not found: {genes_bed}")

        self.target_length = int(train_ds.target_length)
        self.pool_width = int(train_ds.pool_width)
        self.bin_offset = int(train_ds.bin_offset)
        self.device = torch.device(device)

        tdf = train_ds.targets_df
        if "group" not in tdf.columns:
            raise ValueError("targets_df must have a 'group' column for GeneExonIndex")

        sp = train_ds.strand_pair
        rna_indices: list[int] = []
        group_slices: list[tuple[str, int, int]] = []
        offset = 0
        for grp in rna_groups:
            idx = np.flatnonzero(tdf["group"].to_numpy() == grp)
            if len(idx) == 0:
                continue
            if sp is not None and set(sp[idx].tolist()) != set(idx.tolist()):
                raise ValueError(
                    f"RNA group '{grp}' is not closed under strand_pair; RC invariance broken"
                )
            rna_indices.extend(idx.tolist())
            group_slices.append((grp, offset, offset + len(idx)))
            offset += len(idx)

        if not rna_indices:
            raise ValueError(f"No tracks matched rna_groups={rna_groups}")

        self.rna_track_idx = torch.tensor(rna_indices, dtype=torch.long, device=self.device)
        self.group_slices = group_slices  # list of (name, start, end) inside rna_track_idx

        sub_tdf = tdf.iloc[rna_indices]
        if "clip_soft" in sub_tdf.columns:
            cs = torch.tensor(
                sub_tdf["clip_soft"].to_numpy(dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(1)
        else:
            cs = None
        self.clip_soft = cs
        ss = sub_tdf["sum_stat"].astype(str).to_numpy()
        self.is_sqrt = torch.tensor(
            ["_sqrt" in s for s in ss], dtype=torch.bool, device=self.device
        ).unsqueeze(1)
        self.is_exp75 = torch.tensor(
            ["_exp75" in s for s in ss], dtype=torch.bool, device=self.device
        ).unsqueeze(1)

        # Read GENCODE exons BED (6-column BED: chrom, start, end, name, score, strand)
        ex = pd.read_csv(
            genes_bed,
            sep="\t",
            header=None,
            usecols=[0, 1, 2, 3],
            names=["chrom", "start", "end", "name"],
            dtype={"chrom": str, "start": np.int64, "end": np.int64, "name": str},
        )
        ex["gid"] = ex["name"].str.split(".").str[0]
        # Pre-group per-chromosome exon intervals as pure numpy arrays sorted by gene start
        # so window overlap lookup is O(log N) via searchsorted (~1s for 16,000 windows).
        genes_by_chr: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]] = {}
        for chrom, cdf in ex.groupby("chrom", sort=False):
            g_starts, g_ends, g_exons = [], [], []
            for _, gd in cdf.groupby("gid", sort=False):
                s_arr = gd["start"].to_numpy(dtype=np.int64)
                e_arr = gd["end"].to_numpy(dtype=np.int64)
                g_starts.append(int(s_arr.min()))
                g_ends.append(int(e_arr.max()))
                g_exons.append((s_arr, e_arr))
            order = np.argsort(g_starts)
            s_sorted = np.asarray(g_starts, dtype=np.int64)[order]
            e_sorted = np.asarray(g_ends, dtype=np.int64)[order]
            # Prefix max of gene end allows exact O(log N) left bound pruning
            e_pmax = np.maximum.accumulate(e_sorted)
            exons_sorted = [g_exons[i] for i in order]
            genes_by_chr[str(chrom)] = (s_sorted, e_sorted, e_pmax, exons_sorted)

        # Pre-index strictly ONLY the windows present in train_ds.seq_indexes
        self.window_exons: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        L = self.target_length
        pool = self.pool_width
        n_total_genes = 0
        n_nonempty = 0

        chrom_arr = train_ds.seqs_bed["chrom"].astype(str).to_numpy()
        start_arr = train_ds.seqs_bed["start"].to_numpy(dtype=np.int64)

        for seq_idx in train_ds.seq_indexes:
            seq_idx_int = int(seq_idx)
            chrom = chrom_arr[seq_idx_int]
            entry_chr = genes_by_chr.get(chrom)
            if entry_chr is None:
                continue
            s_sorted, e_sorted, e_pmax, exons_sorted = entry_chr
            out_start = int(start_arr[seq_idx_int]) + self.bin_offset
            out_end = out_start + L * pool

            # Genes overlapping [out_start, out_end): start < out_end AND end > out_start
            hi_g = int(np.searchsorted(s_sorted, out_end, side="left"))
            if hi_g == 0:
                continue
            lo_g = int(np.searchsorted(e_pmax[:hi_g], out_start, side="right"))
            if lo_g >= hi_g:
                continue

            gene_bins_list: list[np.ndarray] = []
            for gi in range(lo_g, hi_g):
                if e_sorted[gi] <= out_start:
                    continue
                s_ex, e_ex = exons_sorted[gi]
                b0 = np.maximum(0, (s_ex - out_start) // pool)
                b1 = np.minimum(L, -(-(e_ex - out_start) // pool))
                valid = b1 > b0
                if not valid.any():
                    continue
                segs = [np.arange(int(a), int(b), dtype=np.int32) for a, b in zip(b0[valid], b1[valid])]
                ub = np.unique(np.concatenate(segs)) if len(segs) > 1 else segs[0]
                if len(ub) >= min_exon_bins:
                    gene_bins_list.append(ub)
            if not gene_bins_list:
                continue
            union_bins = np.unique(np.concatenate(gene_bins_list)).astype(np.int64)
            G = len(gene_bins_list)
            M = np.zeros((len(union_bins), G), dtype=np.float32)
            for gi, gb in enumerate(gene_bins_list):
                pos = np.searchsorted(union_bins, gb)
                M[pos, gi] = 1.0
            self.window_exons[seq_idx_int] = (union_bins, M)
            n_nonempty += 1
            n_total_genes += G

        self.num_indexed_windows = len(train_ds.seq_indexes)
        self.num_nonempty_windows = n_nonempty
        self.num_total_genes = n_total_genes

    def gene_log2_expr(
        self,
        cov_b: torch.Tensor,
        seq_idx: int,
        is_rc: bool,
    ) -> Optional[torch.Tensor]:
        """Compute exact E022 log2(exon_sum + 1) of shape (T_rna, G) for one window.

        Args:
            cov_b: (T, L) coverage tensor on device.
            seq_idx: integer row index into sequences.bed.
            is_rc: whether reverse-complement augmentation was applied to cov_b.
        """
        entry = self.window_exons.get(seq_idx)
        if entry is None:
            return None
        union_bins_np, mat_np = entry
        if is_rc:
            bins_np = (self.target_length - 1) - union_bins_np
        else:
            bins_np = union_bins_np
        bins_t = torch.as_tensor(bins_np, dtype=torch.long, device=cov_b.device)
        mat_t = torch.as_tensor(mat_np, dtype=torch.float32, device=cov_b.device)

        sub = cov_b.index_select(0, self.rna_track_idx).index_select(1, bins_t)
        u = _untransform_e022_tracks(sub, self.clip_soft, self.is_sqrt, self.is_exp75)
        exon_sums = torch.matmul(u, mat_t)  # (T_rna, G)
        return torch.log2(exon_sums + 1.0)

    def gene_log1p_native(
        self,
        cov_b: torch.Tensor,
        seq_idx: int,
        is_rc: bool,
    ) -> Optional[torch.Tensor]:
        """Compute bounded log1p(sum_exons(cov)) directly in native sum_sqrt output space.

        Avoids differentiating through E022's quadratic/quartic inverse transform so
        gradients stay strictly bounded (<= 1.0) everywhere.
        """
        entry = self.window_exons.get(seq_idx)
        if entry is None:
            return None
        union_bins_np, mat_np = entry
        bins_np = (self.target_length - 1) - union_bins_np if is_rc else union_bins_np
        bins_t = torch.as_tensor(bins_np, dtype=torch.long, device=cov_b.device)
        mat_t = torch.as_tensor(mat_np, dtype=torch.float32, device=cov_b.device)
        sub = cov_b.index_select(0, self.rna_track_idx).index_select(1, bins_t).float().clamp(min=0.0)
        exon_sums = torch.matmul(sub, mat_t)  # (T_rna, G)
        return torch.log1p(exon_sums)


class GeneExonLoss:
    """Differentiable gene-exon abundance + within-group cross-tissue specificity MSE."""

    def __init__(
        self,
        index: GeneExonIndex,
        lam: float = 0.025,
        spec_weight: float = 2.0,
    ):
        self.index = index
        self.lam = float(lam)
        self.spec_weight = float(spec_weight)

    def __call__(
        self,
        yh_cov: torch.Tensor,
        y_cov: torch.Tensor,
        seq_indices: torch.Tensor,
        rc_flags: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, int]:
        """Return (mean_loss_over_genes, n_genes) for a human (di==0) batch."""
        B = yh_cov.shape[0]
        seq_list = seq_indices.detach().cpu().tolist()
        rc_list = (
            rc_flags.detach().cpu().tolist()
            if rc_flags is not None
            else [False] * B
        )
        total_loss = yh_cov.new_zeros((), dtype=torch.float32)
        total_genes = 0
        for b in range(B):
            e_pred = self.index.gene_log2_expr(yh_cov[b], int(seq_list[b]), bool(rc_list[b]))
            if e_pred is None:
                continue
            with torch.no_grad():
                e_true = self.index.gene_log2_expr(y_cov[b], int(seq_list[b]), bool(rc_list[b]))
            G = e_pred.shape[1]
            diff = e_pred - e_true
            # Abundance MSE summed over genes (weighted by G so every gene counts equally)
            l_abund = (diff * diff).mean(dim=0).sum()
            # Within-group cross-tissue deviation MSE
            if self.spec_weight > 0.0:
                l_spec = yh_cov.new_zeros((), dtype=torch.float32)
                n_spec_tracks = 0
                for _, s0, s1 in self.index.group_slices:
                    dg = diff[s0:s1]
                    dg_c = dg - dg.mean(dim=0, keepdim=True)
                    l_spec = l_spec + (dg_c * dg_c).sum()
                    n_spec_tracks += (s1 - s0)
                l_spec = l_spec / max(n_spec_tracks, 1)
                total_loss = total_loss + l_abund + self.spec_weight * l_spec
            else:
                total_loss = total_loss + l_abund
            total_genes += G

        if total_genes == 0:
            return yh_cov.new_zeros((), dtype=torch.float32), 0
        return total_loss / float(total_genes), total_genes


class OnlineEnsembleDistill:
    """Frozen multi-teacher ensemble for online target & synthetic ISM-Delta distillation.

    Kept outside nn.Module parameter tree so DDP, optimizers, and checkpoints never
    touch teacher weights. All teachers must share the exact same architecture and
    be trained strictly on the same train folds (zero held-out fold leakage).
    """

    def __init__(
        self,
        model_params: dict,
        teacher_paths: list[str],
        alpha: float = 0.5,
        device: torch.device | str = "cpu",
        mix_dtype: torch.dtype = torch.bfloat16,
        compile_teachers: bool = False,
        delta_cfg: Optional[dict] = None,
        targets_df: Optional[pd.DataFrame] = None,
    ):
        if not teacher_paths:
            raise ValueError("OnlineEnsembleDistill requires at least one teacher path")
        self.alpha = float(alpha)
        self.device = torch.device(device)
        self.mix_dtype = mix_dtype
        self.teacher_paths = list(teacher_paths)

        self.teachers: list[torch.nn.Module] = []
        for path in self.teacher_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Teacher checkpoint not found: {path}")
            sn = seqnn.SeqNN(model_params)
            sn.restore(path, strict=True)
            m = sn.model.to(self.device)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            if compile_teachers and self.device.type == "cuda":
                m = torch.compile(m)
            self.teachers.append(m)

        # Optional synthetic active-peak ISM-Delta config
        dcfg = delta_cfg or {}
        self.delta_enabled = bool(dcfg.get("enabled", False))
        self.delta_every = int(dcfg.get("every_n_human_steps", 2))
        self.delta_mut_bp = int(dcfg.get("mut_bp", 6))
        self.delta_margin_bins = int(dcfg.get("margin_bins", 1024))
        self.delta_local_radius = int(dcfg.get("local_radius_bins", 32))
        self.delta_gene_weight = float(dcfg.get("lambda_delta_gene", 0.05))
        self.delta_cov_weight = float(dcfg.get("lambda_delta_cov", 0.02))
        self.delta_gene_floor = float(dcfg.get("gene_norm_floor", 0.05))
        self.delta_cov_floor = float(dcfg.get("cov_norm_floor", 0.05))
        self.delta_max_ratio = float(dcfg.get("max_ratio", 20.0))
        self.delta_gene_space = str(dcfg.get("gene_space", "untransformed"))
        self.delta_peak_power = float(dcfg.get("peak_power", 2.0))
        self.pool_width = int(dcfg.get("pool_width", 32))
        self.crop_bp = int(dcfg.get("crop_bp", 0))

        self.peak_track_idx: Optional[torch.Tensor] = None
        if self.delta_enabled:
            if targets_df is None or "group" not in targets_df.columns:
                raise ValueError("ISM-Delta requires human targets_df with 'group' column")
            peak_groups = tuple(dcfg.get("peak_groups", ("dnase", "catlas", "H3K27ac")))
            pidx = np.flatnonzero(targets_df["group"].isin(peak_groups).to_numpy())
            if len(pidx) == 0:
                raise ValueError(f"No tracks matched peak_groups={peak_groups}")
            self.peak_track_idx = torch.tensor(pidx, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def predict_ensemble(
        self,
        x: torch.Tensor,
        di: int,
        model_di=None,
    ) -> torch.Tensor:
        """Mean coverage prediction (B, T, L) across all frozen teachers."""
        acc = None
        dev_type = self.device.type
        with torch.autocast(device_type=dev_type, dtype=self.mix_dtype):
            for t_model in self.teachers:
                y_k = t_model(x, di, di=model_di).coverage.float()
                acc = y_k if acc is None else (acc + y_k)
        return acc / float(len(self.teachers))

    @torch.no_grad()
    def sample_active_peak_mutations(
        self,
        x: torch.Tensor,
        y_ens: torch.Tensor,
    ) -> tuple[torch.Tensor, list[int]]:
        """Create synthetic 1-peak local motif perturbations on active chromatin bins.

        100% synthetic (zero variant databases): samples one active bin b* per window
        with probability proportional to (mean chromatin activity)^peak_power, then
        cyclically shifts `delta_mut_bp` non-N bases inside that bin's 32 bp span.
        """
        B, C, S = x.shape
        L = y_ens.shape[2]
        lo = min(self.delta_margin_bins, L // 4)
        hi = max(lo + 1, L - lo)

        # (B, hi - lo) chromatin activity score
        chrom = y_ens.index_select(1, self.peak_track_idx)[:, :, lo:hi].float().mean(dim=1)
        weights = chrom.clamp(min=0.0).pow(self.delta_peak_power) + 1e-6
        probs = weights / weights.sum(dim=1, keepdim=True)
        rel_bins = torch.multinomial(probs, num_samples=1).squeeze(1)  # (B,)
        peak_bins = (rel_bins + lo).cpu().tolist()

        x_mut = x.clone()
        mut_len = self.delta_mut_bp
        pool = self.pool_width
        half = mut_len // 2

        for b, b_star in enumerate(peak_bins):
            center = self.crop_bp + b_star * pool + pool // 2
            p0 = max(0, min(S - mut_len, center - half))
            p1 = p0 + mut_len
            seg = x_mut[b, :, p0:p1]  # (4, mut_len)
            col_sum = seg.sum(dim=0)  # 1 for A/C/G/T, 0 for N
            valid = col_sum > 0.5
            if not valid.any():
                continue
            orig_base = seg.argmax(dim=0)  # (mut_len,)
            shift = torch.randint(1, 4, (mut_len,), device=x.device)
            new_base = (orig_base + shift) % 4
            new_seg = torch.zeros_like(seg)
            valid_pos = torch.nonzero(valid, as_tuple=False).squeeze(1)
            new_seg[new_base[valid_pos], valid_pos] = 1.0
            x_mut[b, :, p0:p1] = new_seg

        return x_mut, peak_bins

    def compute_delta_loss(
        self,
        yh: torch.Tensor,
        yh_mut: torch.Tensor,
        y_ens: torch.Tensor,
        y_ens_mut: torch.Tensor,
        peak_bins: list[int],
        gene_index: Optional[GeneExonIndex],
        seq_indices: Optional[torch.Tensor],
        rc_flags: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (total_delta_loss, raw_gene_delta_loss, raw_cov_delta_loss)."""
        B, _, L = yh.shape
        rad = self.delta_local_radius

        # 1. Local chromatin/coverage delta loss around mutated peak b*
        l_cov_sum = yh.new_zeros((), dtype=torch.float32)
        for b, b_star in enumerate(peak_bins):
            b0 = max(0, b_star - rad)
            b1 = min(L, b_star + rad + 1)
            dc_pred = torch.log1p(yh_mut[b, :, b0:b1].float().clamp(min=0.0)) - torch.log1p(
                yh[b, :, b0:b1].float().clamp(min=0.0)
            )
            with torch.no_grad():
                dc_ens = torch.log1p(y_ens_mut[b, :, b0:b1].float().clamp(min=0.0)) - torch.log1p(
                    y_ens[b, :, b0:b1].float().clamp(min=0.0)
                )
                denom = (dc_ens * dc_ens).mean() + self.delta_cov_floor
            l_cov_sum = l_cov_sum + (((dc_pred - dc_ens) ** 2).mean() / denom).clamp(
                max=self.delta_max_ratio
            )
        l_cov = l_cov_sum / float(B)

        # 2. Window-wide gene-exon log2FC delta loss (captures both proximal & distal!)
        l_gene = yh.new_zeros((), dtype=torch.float32)
        if gene_index is not None and seq_indices is not None and self.delta_gene_weight > 0.0:
            seq_list = seq_indices.detach().cpu().tolist()
            rc_list = (
                rc_flags.detach().cpu().tolist()
                if rc_flags is not None
                else [False] * B
            )
            g_loss_acc = yh.new_zeros((), dtype=torch.float32)
            n_genes = 0
            expr_fn = (
                gene_index.gene_log1p_native
                if self.delta_gene_space == "log1p_native"
                else gene_index.gene_log2_expr
            )
            for b in range(B):
                sidx = int(seq_list[b])
                irc = bool(rc_list[b])
                ep_ref = expr_fn(yh[b], sidx, irc)
                if ep_ref is None:
                    continue
                ep_mut = expr_fn(yh_mut[b], sidx, irc)
                de_pred = ep_mut - ep_ref  # (T_rna, G)
                with torch.no_grad():
                    ee_ref = expr_fn(y_ens[b], sidx, irc)
                    ee_mut = expr_fn(y_ens_mut[b], sidx, irc)
                    de_ens = ee_mut - ee_ref  # (T_rna, G)
                    # Floor-stabilized per-gene relative MSE gives distal genes equal voice
                    denom_g = (de_ens * de_ens).sum(dim=0) + self.delta_gene_floor
                err_g = (((de_pred - de_ens) ** 2).sum(dim=0) / denom_g).clamp(
                    max=self.delta_max_ratio
                )
                g_loss_acc = g_loss_acc + err_g.sum()
                n_genes += int(de_pred.shape[1])
            if n_genes > 0:
                l_gene = g_loss_acc / float(n_genes)

        total = self.delta_gene_weight * l_gene + self.delta_cov_weight * l_cov
        return total, l_gene.detach(), l_cov.detach()


def setup_eqtl_explorer_losses(
    params: dict,
    model_params: dict,
    train_data: list,
    device: torch.device | str,
    mix_dtype: torch.dtype,
    out_dir: Optional[str] = None,
) -> tuple[Optional[GeneExonIndex], Optional[GeneExonLoss], Optional[OnlineEnsembleDistill]]:
    """Build optional GeneExonLoss and OnlineEnsembleDistill from params['train']."""
    ge_cfg = params.get("gene_exon_loss") or {}
    ed_cfg = params.get("ensemble_distill") or {}
    delta_cfg = ed_cfg.get("delta") or {}

    need_gene_index = bool(ge_cfg.get("enabled", False)) or (
        bool(ed_cfg.get("enabled", False))
        and bool(delta_cfg.get("enabled", False))
        and float(delta_cfg.get("lambda_delta_gene", 0.0)) > 0.0
    )

    gene_index: Optional[GeneExonIndex] = None
    gene_exon_loss: Optional[GeneExonLoss] = None
    if need_gene_index:
        genes_bed = ge_cfg.get("genes_bed") or delta_cfg.get("genes_bed")
        if not genes_bed:
            raise ValueError("gene_exon_loss / delta requires 'genes_bed' path")
        rna_groups = tuple(ge_cfg.get("rna_groups", ("gtex", "encode-rna", "smart")))
        min_bins = int(ge_cfg.get("min_exon_bins", 1))
        gene_index = GeneExonIndex(
            train_data[0],
            genes_bed=genes_bed,
            rna_groups=rna_groups,
            min_exon_bins=min_bins,
            device=device,
        )
        if bool(ge_cfg.get("enabled", False)) and float(ge_cfg.get("lambda", 0.0)) > 0.0:
            gene_exon_loss = GeneExonLoss(
                gene_index,
                lam=float(ge_cfg.get("lambda", 0.025)),
                spec_weight=float(ge_cfg.get("spec_weight", 2.0)),
            )

    distill: Optional[OnlineEnsembleDistill] = None
    if bool(ed_cfg.get("enabled", False)):
        dcfg_eff = dict(delta_cfg)
        dcfg_eff.setdefault("pool_width", int(train_data[0].pool_width))
        dcfg_eff.setdefault(
            "crop_bp",
            int(getattr(train_data[0], "data_crop_bp", 0))
            + int(getattr(train_data[0], "bin_offset", 0)),
        )
        distill = OnlineEnsembleDistill(
            model_params=model_params,
            teacher_paths=ed_cfg["teachers"],
            alpha=float(ed_cfg.get("alpha", 0.5)),
            device=device,
            mix_dtype=mix_dtype,
            compile_teachers=bool(ed_cfg.get("compile_teachers", params.get("compile", False))),
            delta_cfg=dcfg_eff,
            targets_df=train_data[0].targets_df,
        )

    if out_dir is not None and (gene_index is not None or distill is not None):
        meta = {
            "gene_index": None
            if gene_index is None
            else {
                "num_indexed_windows": gene_index.num_indexed_windows,
                "num_nonempty_windows": gene_index.num_nonempty_windows,
                "num_total_genes": gene_index.num_total_genes,
                "group_slices": gene_index.group_slices,
            },
            "gene_exon_loss": None
            if gene_exon_loss is None
            else {
                "lambda": gene_exon_loss.lam,
                "spec_weight": gene_exon_loss.spec_weight,
            },
            "ensemble_distill": None
            if distill is None
            else {
                "teachers": distill.teacher_paths,
                "alpha": distill.alpha,
                "delta_enabled": distill.delta_enabled,
                "delta_every": distill.delta_every,
                "delta_mut_bp": distill.delta_mut_bp,
                "lambda_delta_gene": distill.delta_gene_weight,
                "lambda_delta_cov": distill.delta_cov_weight,
            },
        }
        with open(f"{out_dir}/eqtl_explorer_setup.json", "w") as f:
            json.dump(meta, f, indent=2)

    return gene_index, gene_exon_loss, distill
