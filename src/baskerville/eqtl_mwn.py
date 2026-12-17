"""Online trunk-conditioned Meta-Weight-Net (MWN) steered by distal eQTL L_margin.

Architecture (128 bp resolution by default, bin_factor=4 over 32 bp bins):
  - Inputs per (batch b, track t, 128 bp bin k):
      * stopgrad(h_{b,k}) projected via LayerNorm(C_trunk) -> Linear(C_trunk, 32)
      * log(poisson_deviance_{b,t,k} + eps)  (non-negative, detached)
      * log(target_{b,t,k} + 1)
      * assay_emb(group_id(t))               (dim=8, strand-pair symmetric)
  - 2-layer MLP (hidden=64, SiLU/GELU, zero-initialized final layer -> w == 1.0 at step 0)
  - Bounded positive raw weights: w_raw = exp(log(max_w) * tanh(out)) in (1/max_w, max_w)
  - Plain batch normalization: w = w_raw / mean(w_raw)  (exact mean(w) == 1.0, NO loss-scale fixing)

Bi-level meta-update (first-order lookahead, every K hg38 steps after warmup):
  1. Sample V folds 2-9 distal in-cCRE SuSiE PIP >= 0.9 pairs (fold0 & fold1 strictly excluded).
  2. In strict IEEE fp32 + eval mode, compute v_eQTL = d L_margin(theta) / d theta_trunk
     where L_margin(s_hat, y) = mean_p clip(m - sign(y_p) * s_hat_p, 0, c) (m=0.01, c=0.05 log2FC),
     forward + RC averaged, explicit major-allele REF/ALT placement, exon-summed matched GTEx RNA.
     Optionally EMA-smoothed across meta-steps (unit-normalized before EMA).
  3. On the current hg38 batch (strict fp32 + eval mode), compute
     s = delta * (J v_eQTL) via central finite difference [f(theta + eps v) - f(theta - eps v)] / (2 eps)
     summed to 128 bp bins, and update MWN params phi by minimizing -mean(w(phi) * stopgrad(s_norm))
     via exact track-chunked autograd + AdamW.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from baskerville import dataset, dna, metrics

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


# -- precision & finite-difference helpers -----------------------------------------


@contextlib.contextmanager
def strict_fp32_context(device_type: str = "cuda", require_ieee_triton: bool = False):
    """Disable TF32 and autocast for strict IEEE fp32 eQTL scoring and FD JVP,
    restoring prior settings on exit so bf16 training throughput is unaffected."""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if device_type == "cuda":
        os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
        if require_ieee_triton:
            try:
                import triton  # noqa: PLC0415

                knob = triton.knobs.language.fp32_default
            except Exception:
                knob = None
            if knob is not None and knob != "ieee":
                raise RuntimeError(
                    f"Triton fp32 default is {knob!r}, expected 'ieee' "
                    "(export TRITON_F32_DEFAULT=ieee before Python starts)"
                )
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.set_float32_matmul_precision(prev_prec)


def get_trunk_params(model: nn.Module) -> list[nn.Parameter]:
    """Return all trainable trunk.* parameters in deterministic order."""
    params = [
        p for n, p in model.named_parameters() if n.startswith("trunk.") and p.requires_grad
    ]
    if not params:
        raise ValueError("No trainable 'trunk.*' parameters found in model")
    return params


class FlatParams:
    """Flat float32 view helpers for a list of parameters (matches per_bin_scoring)."""

    def __init__(self, params: list[nn.Parameter]):
        self.params = list(params)
        self.sizes = [p.numel() for p in self.params]
        self.total = sum(self.sizes)

    def flat(self) -> torch.Tensor:
        return torch.cat([p.detach().float().reshape(-1) for p in self.params])

    def chunks(self, vec: torch.Tensor) -> list[torch.Tensor]:
        return [c.view_as(p) for c, p in zip(torch.split(vec, self.sizes), self.params)]

    @torch.no_grad()
    def set(self, vec: torch.Tensor) -> None:
        for p, c in zip(self.params, self.chunks(vec)):
            p.copy_(c.to(p.dtype))


def eps_for(theta0: torch.Tensor, v: torch.Tensor, eps_rel: float) -> float:
    return float(eps_rel * theta0.norm() / v.norm().clamp_min(1e-30))


def fd_jvp(
    model_fn: Callable[[], torch.Tensor],
    fp: FlatParams,
    theta0: torch.Tensor,
    v: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Central finite difference [f(theta0 + eps v) - f(theta0 - eps v)] / (2 eps);
    restores theta0 exactly even if an exception occurs."""
    try:
        with torch.no_grad():
            fp.set(theta0 + eps * v)
            fplus = model_fn().float()
            fp.set(theta0 - eps * v)
            fminus = model_fn().float()
    finally:
        fp.set(theta0)
    return (fplus - fminus) / (2.0 * eps)


def output_delta(
    loss_fn: nn.Module,
    cov: torch.Tensor,
    y: torch.Tensor,
    target_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """delta = d(mean-batch coverage loss)/d(cov), float32, (B, T, L).
    Note: matches the exact training loss scaling (mean over B and tracks)."""
    cov_v = cov.detach().float().clone().requires_grad_(True)
    with torch.enable_grad():
        loss = loss_fn(cov_v, y.detach().float(), target_w)
        (delta,) = torch.autograd.grad(loss, cov_v)
    return delta.detach()


# -- differentiable untransform & eQTL coordinate helpers --------------------------


class UntransformSpec:
    """Precomputed GPU tensors for fast autograd-safe untransform of coverage preds."""

    def __init__(self, targets_df: pd.DataFrame, device: torch.device | str):
        self.has_clip_soft = "clip_soft" in targets_df.columns
        if self.has_clip_soft:
            cs = targets_df["clip_soft"].to_numpy(dtype=np.float32)
            self.clip_soft = torch.as_tensor(cs, device=device, dtype=torch.float32)
        else:
            self.clip_soft = None
        ss = targets_df["sum_stat"].astype(str).to_numpy()
        self.sqrt_mask = torch.as_tensor(
            np.array(["_sqrt" in s for s in ss], dtype=bool), device=device
        )
        self.exp75_mask = torch.as_tensor(
            np.array(["_exp75" in s for s in ss], dtype=bool), device=device
        )

    def apply(self, preds: torch.Tensor, track_idx: torch.Tensor) -> torch.Tensor:
        """Out-of-place differentiable untransform on preds (K, B_exon) for track_idx (K,)."""
        y = preds
        if self.clip_soft is not None:
            cs = self.clip_soft.index_select(0, track_idx).unsqueeze(1).to(y.dtype)
            y = torch.where(y > cs, cs - 1.0 + (y - cs + 1.0) ** 2, y)
        sm = self.sqrt_mask.index_select(0, track_idx).unsqueeze(1)
        if sm.any():
            y = torch.where(sm, -1.0 + (y + 1.0) ** 2, y)
        em = self.exp75_mask.index_select(0, track_idx).unsqueeze(1)
        if em.any():
            y = torch.where(em, -1.0 + torch.clamp(y + 1.0, min=0.0) ** (4.0 / 3.0), y)
        return y


def _central_bounds(chroms, starts, ends, min_context: int = 196_608):
    """Identical to evalpipe.central_bounds."""
    df = pd.DataFrame({"chrom": chroms, "start": starts, "end": ends})
    lo = df.start.to_numpy(np.int64).copy()
    hi = df.end.to_numpy(np.int64).copy()
    for _, d in df.groupby("chrom", sort=False):
        d = d.sort_values("start")
        ix = d.index.to_numpy()
        c = (d.start.to_numpy() + d.end.to_numpy()) // 2
        for a, b, ca, cb in zip(ix[:-1], ix[1:], c[:-1], c[1:]):
            if df.start[b] < df.end[a]:
                m = (ca + cb) // 2
                hi[a] = min(hi[a], m)
                lo[b] = max(lo[b], m)
    if min_context:
        lo = np.maximum(lo, df.start.to_numpy(np.int64) + min_context)
        hi = np.minimum(hi, df.end.to_numpy(np.int64) - min_context)
        hi = np.maximum(hi, lo)
    return lo, hi


def _default_tissue_tracks(targets_df: pd.DataFrame) -> dict[str, list[int]]:
    d = targets_df["description"].astype(str)
    grp = targets_df["group"].astype(str) if "group" in targets_df.columns else pd.Series([""] * len(targets_df))
    out: dict[str, list[int]] = {}
    for i, (desc, g) in enumerate(zip(d, grp)):
        if desc.startswith("RNA:") and g == "gtex":
            out.setdefault(desc[4:], []).append(i)
    return out


def _tissue_key(t: str) -> str:
    k = t.lower().replace("-", "_")
    return {"cells_ebv_transformed_lymphocytes": "cells_lcl_ebv_transformed_lymphocytes"}.get(k, k)


def _load_gene_exons(genes_bed: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    df = pd.read_csv(
        genes_bed,
        sep="\t",
        header=None,
        usecols=range(6),
        names=["chrom", "start", "end", "name", "score", "strand"],
        dtype={"chrom": str, "name": str},
    )
    df["gid"] = df["name"].str.split(".").str[0]
    segs = {}
    for gid, grp in df.groupby("gid", sort=False):
        segs[str(gid)] = (grp["start"].to_numpy(np.int64), grp["end"].to_numpy(np.int64))
    return segs


@dataclasses.dataclass(frozen=True)
class EqtlPair:
    snp: str
    gene: str
    split: str
    window: int
    pos: int
    i0: int
    ref: str
    alt: str
    afc_mean: float
    sign_y: float
    exon_bins: np.ndarray      # int64 (B_exon,)
    track_idx: np.ndarray      # int64 (K,)
    track_weights: np.ndarray  # float32 (K,), sum == 1.0


class EqtlPairPool:
    """Zero-leakage folds 2-9 steering pool + read-only fold 1 monitor pool.

    Enforces hard assertions that:
      - 0 test-fold (fold0) rows appear anywhere in train or valid pools
      - 0 valid-fold (fold1) rows appear in the training steering pool
      - Sequence zarr handles are opened LAZILY on first fetch (fork-safe with DataLoader workers).
    """

    def __init__(
        self,
        pairs_tsv: str,
        genes_bed: str,
        seq_data_dir: str,
        targets_df: pd.DataFrame,
        train_splits: tuple[str, ...] = tuple(f"fold{i}" for i in range(2, 10)),
        val_split: str = "fold1",
        excluded_splits: tuple[str, ...] = ("fold0",),
        min_context_bp: int = 196_608,
        pool_width: int = 32,
        target_length: int = 16384,
        bin_offset: int = 0,
    ):
        self.seq_data_dir = seq_data_dir
        self.targets_file = os.path.join(seq_data_dir, "targets.txt")
        self.pool_width = int(pool_width)
        self.target_length = int(target_length)
        self.bin_offset = int(bin_offset)
        self.seq_len = self.pool_width * self.target_length
        self._datasets: dict[str, dataset.SeqDataset] = {}

        raw_df = pd.read_csv(pairs_tsv, sep="\t", dtype={"gene": str})
        # Hard hygiene checks
        for excl in excluded_splits:
            if (raw_df["split"] == excl).any():
                raise ValueError(f"HYGIENE VIOLATION: excluded split {excl!r} found in {pairs_tsv}")
        if set(train_splits) & set(excluded_splits):
            raise ValueError("train_splits overlaps excluded_splits")
        if val_split in train_splits:
            raise ValueError("val_split overlaps train_splits")

        df = raw_df[~raw_df["mixed_afc_sign"].astype(bool)].copy()
        df = df[df["afc_mean"].notna() & (df["afc_mean"] != 0.0)].reset_index(drop=True)

        # Load sequences.bed per split to resolve window coordinates and central bounds
        seqs_bed = pd.read_csv(
            os.path.join(seq_data_dir, "sequences.bed"),
            sep="\t",
            header=None,
            names=["chrom", "start", "end", "split"],
        )
        split_beds: dict[str, pd.DataFrame] = {}
        for sp in set(train_splits) | {val_split}:
            sub = seqs_bed[seqs_bed["split"] == sp].reset_index(drop=True)
            sub["out_start"] = sub["start"] + self.bin_offset
            sub["out_end"] = sub["out_start"] + self.seq_len
            sub["lo"], sub["hi"] = _central_bounds(
                sub["chrom"].to_numpy(),
                sub["out_start"].to_numpy(),
                sub["out_end"].to_numpy(),
                min_context=min_context_bp,
            )
            split_beds[sp] = sub

        gtex_tracks = _default_tissue_tracks(targets_df)
        segs = _load_gene_exons(genes_bed)

        def build_pairs(sub_df: pd.DataFrame) -> list[EqtlPair]:
            out: list[EqtlPair] = []
            half = self.pool_width // 2
            for r in sub_df.itertuples(index=False):
                sp = str(r.split)
                wi = int(r.window)
                w = split_beds[sp].iloc[wi]
                i0 = int(r.pos) - 1 - int(w["start"])
                if not (0 <= i0 < self.seq_len):
                    continue
                g = segs.get(str(r.gene))
                if g is None:
                    continue
                out_start = int(w["out_start"])
                blo = max(0, -(-(int(w["lo"]) - out_start - half) // self.pool_width))
                bhi = min(
                    self.target_length,
                    -(-(int(w["hi"]) - out_start - half) // self.pool_width),
                )
                b_list = [
                    np.arange(
                        max(blo, (int(s) - out_start) // self.pool_width),
                        min(bhi, -(-(int(e) - out_start) // self.pool_width)),
                        dtype=np.int64,
                    )
                    for s, e in zip(g[0], g[1])
                ]
                ebins = np.unique(np.concatenate(b_list)) if b_list else np.zeros(0, np.int64)
                if len(ebins) == 0:
                    continue
                tissues = str(r.tissues).split(",")
                t_lists = [gtex_tracks[_tissue_key(t)] for t in tissues if _tissue_key(t) in gtex_tracks]
                if not t_lists:
                    continue
                all_tracks: list[int] = []
                all_w: list[float] = []
                n_t = len(t_lists)
                for tl in t_lists:
                    wt = 1.0 / (n_t * len(tl))
                    for ti in tl:
                        all_tracks.append(int(ti))
                        all_w.append(wt)
                afc = float(r.afc_mean)
                out.append(
                    EqtlPair(
                        snp=str(r.snp),
                        gene=str(r.gene),
                        split=sp,
                        window=wi,
                        pos=int(r.pos),
                        i0=i0,
                        ref=str(r.ref),
                        alt=str(r.alt),
                        afc_mean=afc,
                        sign_y=1.0 if afc > 0.0 else -1.0,
                        exon_bins=ebins,
                        track_idx=np.asarray(all_tracks, dtype=np.int64),
                        track_weights=np.asarray(all_w, dtype=np.float32),
                    )
                )
            return out

        train_df = df[df["split"].isin(train_splits)].reset_index(drop=True)
        val_df = df[df["split"] == val_split].reset_index(drop=True)
        self.train_pairs: list[EqtlPair] = build_pairs(train_df)
        self.val_pairs: list[EqtlPair] = build_pairs(val_df)

        # Final hygiene assertions on constructed pools
        if any(p.split in excluded_splits or p.split == val_split for p in self.train_pairs):
            raise RuntimeError("HYGIENE VIOLATION in train_pairs")
        if any(p.split != val_split for p in self.val_pairs):
            raise RuntimeError("HYGIENE VIOLATION in val_pairs")
        if not self.train_pairs:
            raise ValueError("EqtlPairPool has 0 training pairs")

    def get_sequence(self, split: str, window: int) -> torch.Tensor:
        """Lazily open split's SeqDataset (fork-safe) and return stored (4, L) sequence."""
        ds = self._datasets.get(split)
        if ds is None:
            ds = dataset.SeqDataset(
                self.seq_data_dir,
                split_label=split,
                mode="eval",
                targets_file=self.targets_file,
                skip_genes=True,
            )
            self._datasets[split] = ds
        return ds[int(window)].sequence

    def make_ref_alt(self, pair: EqtlPair) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Explicit major-allele REF/ALT sequence placement on stored window."""
        x_stored = self.get_sequence(pair.split, pair.window)
        i0 = pair.i0
        r_idx = BASE.get(pair.ref)
        a_idx = BASE.get(pair.alt)
        if r_idx is None or a_idx is None:
            return None
        if x_stored[r_idx, i0] == 1:
            x_ref = x_stored
            x_alt = x_stored.clone()
            x_alt[:, i0] = 0
            x_alt[a_idx, i0] = 1
            return x_ref, x_alt
        if x_stored[a_idx, i0] == 1:
            x_alt = x_stored
            x_ref = x_stored.clone()
            x_ref[:, i0] = 0
            x_ref[r_idx, i0] = 1
            return x_ref, x_alt
        return None


# -- Meta-Weight-Net ---------------------------------------------------------------


def build_track_group_ids(
    targets_df: pd.DataFrame | None, num_targets: int
) -> tuple[np.ndarray, list[str]]:
    """Map each track t -> integer group id (uses targets_df['group'] if present, else 'assay')."""
    if targets_df is None or len(targets_df) != num_targets:
        return np.zeros(num_targets, dtype=np.int64), ["all"]
    col = "group" if "group" in targets_df.columns else ("assay" if "assay" in targets_df.columns else None)
    if col is None:
        return np.zeros(num_targets, dtype=np.int64), ["all"]
    vals = targets_df[col].astype(str).tolist()
    names = sorted(set(vals))
    name_to_id = {n: i for i, n in enumerate(names)}
    return np.asarray([name_to_id[v] for v in vals], dtype=np.int64), names


class MetaWeightNet(nn.Module):
    """Lightweight trunk-conditioned Meta-Weight-Net operating at 128 bp resolution.

    Exact factored Layer 1 + track-chunked forward/backward uses < 300 MB VRAM on
    B=4, T=768, L_128=4096 while being mathematically identical to monolithic MLP autograd.
    """

    def __init__(
        self,
        trunk_channels: int,
        track_group_ids: np.ndarray,
        *,
        trunk_bottleneck: int = 32,
        assay_emb_dim: int = 8,
        hidden_dim: int = 64,
        max_weight: float = 4.0,
        bin_factor: int = 4,
        loss_eps: float = 1e-4,
        act_name: str = "silu",
        chunk_t: int = 64,
    ):
        super().__init__()
        self.trunk_channels = int(trunk_channels)
        self.trunk_bottleneck = int(trunk_bottleneck)
        self.assay_emb_dim = int(assay_emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_weight = float(max_weight)
        self.log_max_weight = math.log(self.max_weight)
        self.bin_factor = int(bin_factor)
        self.loss_eps = float(loss_eps)
        self.chunk_t = int(chunk_t)

        tg = np.asarray(track_group_ids, dtype=np.int64)
        self.num_targets = int(len(tg))
        self.num_groups = int(tg.max()) + 1 if len(tg) > 0 else 1
        self.register_buffer("track_group_ids", torch.as_tensor(tg, dtype=torch.long))

        self.trunk_norm = nn.LayerNorm(self.trunk_channels)
        self.trunk_proj = nn.Linear(self.trunk_channels, self.trunk_bottleneck)
        self.assay_emb = nn.Embedding(self.num_groups, self.assay_emb_dim)

        # Factored Layer 1: exact equivalent of Linear(trunk_bottleneck + assay_emb_dim + 2, hidden_dim)
        self.w1_trunk = nn.Linear(self.trunk_bottleneck, self.hidden_dim, bias=False)
        self.w1_assay = nn.Linear(self.assay_emb_dim, self.hidden_dim, bias=False)
        self.w1_scalar = nn.Linear(2, self.hidden_dim, bias=True)
        self.act = nn.GELU() if act_name.lower() == "gelu" else nn.SiLU()

        # Zero-initialized Layer 2 -> exact w == 1.0 everywhere at step 0
        self.w2 = nn.Linear(self.hidden_dim, 1, bias=True)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def extract_features(
        self,
        h_trunk: torch.Tensor,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool detached trunk features, non-negative Poisson deviance, and target to 128 bp.

        Args:
            h_trunk: (B, C_trunk, L)
            y_pred:  (B, T, L)
            y_true:  (B, T, L)
        Returns:
            h_128:          (B, L_128, C_trunk) float32 detached
            log_loss_128:   (B, T, L_128) float32 detached
            log_target_128: (B, T, L_128) float32 detached
        """
        k = self.bin_factor
        with torch.no_grad():
            h = h_trunk.detach().float()
            yp = y_pred.detach().float().clamp_min(0.0)
            yt = y_true.detach().float().clamp_min(0.0)
            # Non-negative Poisson deviance: (yp - yt) - yt * log((yp + eps)/(yt + eps)) >= 0
            dev = ((yp - yt) - yt * (torch.log(yp + 1e-9) - torch.log(yt + 1e-9))).clamp_min(0.0)
            if k > 1:
                if h.shape[-1] % k != 0 or yt.shape[-1] % k != 0:
                    raise ValueError(
                        f"Length not divisible by bin_factor={k}: h={h.shape}, y={yt.shape}"
                    )
                h = h.unflatten(-1, (-1, k)).mean(-1)
                dev = dev.unflatten(-1, (-1, k)).mean(-1)
                yt = yt.unflatten(-1, (-1, k)).mean(-1)
            h_128 = h.transpose(1, 2).contiguous()  # (B, L_128, C_trunk)
            log_loss_128 = torch.log(dev + self.loss_eps)
            log_target_128 = torch.log1p(yt)
        return h_128, log_loss_128, log_target_128

    def _chunk_raw(
        self,
        z_trunk_h: torch.Tensor,
        log_loss_c: torch.Tensor,
        log_target_c: torch.Tensor,
        t0: int,
        t1: int,
    ) -> torch.Tensor:
        """Compute bounded positive raw weights for tracks [t0, t1).

        Args:
            z_trunk_h:    (B, 1, L_128, H) = w1_trunk(trunk_proj(trunk_norm(h_128)))[:, None]
            log_loss_c:   (B, Tc, L_128)
            log_target_c: (B, Tc, L_128)
        Returns:
            w_raw_c:      (B, Tc, L_128) in (1/max_weight, max_weight)
        """
        e_a = self.assay_emb(self.track_group_ids[t0:t1])  # (Tc, assay_emb_dim)
        u_a = self.w1_assay(e_a)[None, :, None, :]          # (1, Tc, 1, H)
        scal = torch.stack([log_loss_c, log_target_c], dim=-1)  # (B, Tc, L_128, 2)
        u_s = self.w1_scalar(scal)                          # (B, Tc, L_128, H)
        hid = self.act(z_trunk_h + u_a + u_s)
        logits = self.w2(hid).squeeze(-1)                   # (B, Tc, L_128)
        return torch.exp(self.log_max_weight * torch.tanh(logits))

    def forward_raw(
        self,
        h_128: torch.Tensor,
        log_loss_128: torch.Tensor,
        log_target_128: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unnormalized w_raw (B, T, L_128) in (1/max_w, max_w)."""
        z_trunk = self.trunk_proj(self.trunk_norm(h_128))
        z_trunk_h = self.w1_trunk(z_trunk).unsqueeze(1)  # (B, 1, L_128, H)
        T = log_loss_128.shape[1]
        chunks = []
        for t0 in range(0, T, self.chunk_t):
            t1 = min(T, t0 + self.chunk_t)
            chunks.append(
                self._chunk_raw(
                    z_trunk_h,
                    log_loss_128[:, t0:t1],
                    log_target_128[:, t0:t1],
                    t0,
                    t1,
                )
            )
        return torch.cat(chunks, dim=1)

    def forward(
        self,
        h_128: torch.Tensor,
        log_loss_128: torch.Tensor,
        log_target_128: torch.Tensor,
    ) -> torch.Tensor:
        """Plain batch-normalized positive weights w (B, T, L_128) with exact mean(w) == 1.0."""
        w_raw = self.forward_raw(h_128, log_loss_128, log_target_128)
        return w_raw / w_raw.mean().clamp_min(1e-12)

    def meta_backward(
        self,
        h_128: torch.Tensor,
        log_loss_128: torch.Tensor,
        log_target_128: torch.Tensor,
        s_128: torch.Tensor,
        *,
        normalize_s: bool = True,
    ) -> tuple[float, torch.Tensor]:
        """Exact track-chunked backward for L_meta(phi) = -mean(w(phi) * stopgrad(s_eff)).

        Uses the exact quotient rule for w = w_raw / mean(w_raw) so gradients w.r.t. all
        MWN parameters are mathematically identical to monolithic autograd while peak
        VRAM stays bounded by chunk_t tracks.
        """
        s = s_128.detach().float()
        if normalize_s:
            rms = s.pow(2).mean().sqrt().clamp_min(1e-12)
            s_eff = s / rms
        else:
            s_eff = s

        # Pass 1 (no grad): compute w_raw, mean M, w, and exact d L_meta / d w_raw
        with torch.no_grad():
            w_raw = self.forward_raw(h_128, log_loss_128, log_target_128)
            M = w_raw.mean().clamp_min(1e-12)
            w = w_raw / M
            ws_mean = (w * s_eff).mean()
            meta_loss_val = float((-ws_mean).item())
            # d/dw_raw [-mean(w_raw / M * s_eff)] = (-s_eff + mean(w * s_eff)) / (N * M)
            g_raw = (-s_eff + ws_mean) / (float(w_raw.numel()) * M)

        # Pass 2 (chunked autograd): exact gradients into trunk_norm, trunk_proj, w1_*, assay_emb, w2
        z_trunk = self.trunk_proj(self.trunk_norm(h_128))
        z_trunk_h = self.w1_trunk(z_trunk).unsqueeze(1)  # (B, 1, L_128, H)
        g_z_trunk_h = torch.zeros_like(z_trunk_h)
        T = log_loss_128.shape[1]
        for t0 in range(0, T, self.chunk_t):
            t1 = min(T, t0 + self.chunk_t)
            z_c = z_trunk_h.detach().requires_grad_(True)
            w_raw_c = self._chunk_raw(
                z_c,
                log_loss_128[:, t0:t1],
                log_target_128[:, t0:t1],
                t0,
                t1,
            )
            (w_raw_c * g_raw[:, t0:t1]).sum().backward()
            g_z_trunk_h.add_(z_c.grad)
        z_trunk_h.backward(g_z_trunk_h)
        return meta_loss_val, w.detach()


# -- capped-margin L_eQTL trunk gradient & fold 1 monitor --------------------------


def compute_pair_rna_and_adjoint(
    y_avg: torch.Tensor,
    ti_t: torch.Tensor,
    bi_t: torch.Tensor,
    w_t: torch.Tensor,
    untrans: UntransformSpec,
    need_grad: bool = False,
) -> tuple[float, torch.Tensor | None]:
    """Compute f(y) = sum_k w_k * log2(clamp(sum_b untransform(y[ti_k, bi_b]), 0) + 1)
    and optionally sparse adjoint df/dy at (ti_t, bi_t)."""
    sub = y_avg.index_select(0, ti_t).index_select(1, bi_t)
    if not need_grad:
        with torch.no_grad():
            u = untrans.apply(sub, ti_t)
            s = torch.clamp(u.double().sum(dim=1), min=0.0)
            val = float((torch.log2(s + 1.0) * w_t.double()).sum().item())
        return val, None

    sub_v = sub.detach().float().clone().requires_grad_(True)
    with torch.enable_grad():
        u = untrans.apply(sub_v, ti_t)
        s = torch.clamp(u.sum(dim=1), min=0.0)
        val_t = (torch.log2(s + 1.0) * w_t).sum()
        (g_sub,) = torch.autograd.grad(val_t, sub_v)
    return float(val_t.detach().item()), g_sub.detach()


def predict_rc_batch(
    model: nn.Module,
    seqs: list[torch.Tensor],
    sp_t: torch.Tensor,
    device: torch.device,
    hi: int = 0,
    model_di=None,
    bs: int = 4,
) -> list[torch.Tensor]:
    """Strict-fp32 forward + RC averaged coverage predictions (list of (T, L) GPU float32)."""
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            chunk = torch.stack(seqs[i : i + bs], dim=0).to(device=device, dtype=torch.float32)
            cov_f = model(chunk, hi, di=model_di).coverage.float()
            cov_r = torch.flip(model(dna.torch_rc(chunk), hi, di=model_di).coverage.float(), [2])[
                :, sp_t, :
            ]
            y_avg = 0.5 * (cov_f + cov_r)
            for j in range(y_avg.shape[0]):
                outs.append(y_avg[j])
    return outs


def compute_l_margin_trunk_grad(
    model: nn.Module,
    trunk_params: list[nn.Parameter],
    pairs: list[EqtlPair],
    pool: EqtlPairPool,
    untrans: UntransformSpec,
    sp_np: np.ndarray,
    device: torch.device,
    *,
    margin: float = 0.01,
    cap: float = 0.05,
    hi: int = 0,
    model_di=None,
    fwd_bs: int = 4,
    grad_batch_mode: str = "bs4",
) -> tuple[torch.Tensor, dict]:
    """Compute exact strict-fp32 trunk gradient of capped-margin L_margin on sampled pairs.

    L_margin(s_hat, y) = mean_p clip(m - sign(y_p) * s_hat_p, min=0, max=c)
    Active pairs (0 < m - sign(y)*s_hat < c) get exact dL/ds_hat = -sign(y)/N_valid.
    Inactive pairs have exact gradient 0 and are skipped in the backward pass.
    """
    n_trunk = sum(p.numel() for p in trunk_params)
    v_acc = torch.zeros(n_trunk, device=device, dtype=torch.float32)
    sp_t = torch.as_tensor(sp_np, device=device, dtype=torch.long)

    # Deduplicate (split, window, ref/alt) sequences across sampled pairs for pass 1
    pair_seqs: list[tuple[EqtlPair, torch.Tensor, torch.Tensor]] = []
    for pair in pairs:
        ra = pool.make_ref_alt(pair)
        if ra is not None:
            pair_seqs.append((pair, ra[0], ra[1]))
    n_valid = len(pair_seqs)
    if n_valid == 0:
        return v_acc, {
            "n_valid": 0,
            "n_active": 0,
            "n_succeeded": 0,
            "n_capped": 0,
            "mean_loss": 0.0,
            "sign_agree": float("nan"),
            "mean_abs_s": 0.0,
            "v_norm": 0.0,
        }

    # Single-pass direct bs4 mode: 1 forward per pair (halves eager IEEE fp32 forwards on B200!)
    if grad_batch_mode == "bs4_direct":
        losses = []
        sign_ok = 0
        abs_s = []
        n_active = 0
        n_succeeded = 0
        n_capped = 0
        L_out = pool.target_length
        for pair, xr, xa in pair_seqs:
            ti_t = torch.as_tensor(pair.track_idx, device=device, dtype=torch.long)
            ti_sp_t = torch.as_tensor(sp_np[pair.track_idx], device=device, dtype=torch.long)
            bi_t = torch.as_tensor(pair.exon_bins, device=device, dtype=torch.long)
            bi_flip_t = torch.as_tensor(L_out - 1 - pair.exon_bins, device=device, dtype=torch.long)
            w_t = torch.as_tensor(pair.track_weights, device=device, dtype=torch.float32)

            x4 = torch.stack(
                [xr, xa, dna.torch_rc(xr[None])[0], dna.torch_rc(xa[None])[0]], dim=0
            ).to(device=device, dtype=torch.float32)
            with torch.enable_grad():
                cov4 = model(x4, hi, di=model_di).coverage.float()
                y_ref_sub = 0.5 * (
                    cov4[0].index_select(0, ti_t).index_select(1, bi_t)
                    + cov4[2].index_select(0, ti_sp_t).index_select(1, bi_flip_t)
                )
                y_alt_sub = 0.5 * (
                    cov4[1].index_select(0, ti_t).index_select(1, bi_t)
                    + cov4[3].index_select(0, ti_sp_t).index_select(1, bi_flip_t)
                )
                u_ref = untrans.apply(y_ref_sub, ti_t)
                u_alt = untrans.apply(y_alt_sub, ti_t)
                rna_ref_t = (torch.log2(torch.clamp(u_ref.sum(dim=1), min=0.0) + 1.0) * w_t).sum()
                rna_alt_t = (torch.log2(torch.clamp(u_alt.sum(dim=1), min=0.0) + 1.0) * w_t).sum()
                s_hat_t = rna_alt_t - rna_ref_t
                s_hat = float(s_hat_t.detach().item())
                signed = pair.sign_y * s_hat
                raw_margin = margin - signed
                losses.append(min(max(raw_margin, 0.0), cap))
                abs_s.append(abs(s_hat))
                if signed > 0.0:
                    sign_ok += 1
                if raw_margin <= 0.0:
                    n_succeeded += 1
                elif raw_margin >= cap:
                    n_capped += 1
                else:
                    n_active += 1
                    scalar = (-pair.sign_y / float(n_valid)) * s_hat_t
                    grads = torch.autograd.grad(scalar, trunk_params, allow_unused=True)
                    g_flat = torch.cat(
                        [
                            (torch.zeros_like(p) if g is None else g).float().reshape(-1)
                            for g, p in zip(grads, trunk_params)
                        ]
                    )
                    v_acc.add_(g_flat)
                    del scalar, grads, g_flat
            del x4, cov4, y_ref_sub, y_alt_sub, u_ref, u_alt, rna_ref_t, rna_alt_t, s_hat_t

        return v_acc, {
            "n_valid": n_valid,
            "n_active": n_active,
            "n_succeeded": n_succeeded,
            "n_capped": n_capped,
            "mean_loss": float(np.mean(losses)),
            "sign_agree": float(sign_ok / n_valid),
            "mean_abs_s": float(np.mean(abs_s)),
            "v_norm": float(v_acc.norm().item()),
        }

    # Pass 1 (no_grad): score REF & ALT in batches to compute s_hat and filter active pairs
    all_seqs: list[torch.Tensor] = []
    for _, xr, xa in pair_seqs:
        all_seqs.append(xr)
        all_seqs.append(xa)
    preds = predict_rc_batch(
        model, all_seqs, sp_t, device, hi=hi, model_di=model_di, bs=fwd_bs
    )
    L_out = preds[0].shape[-1]

    active_jobs = []
    losses = []
    sign_ok = 0
    abs_s = []
    n_succeeded = 0
    n_capped = 0

    for idx, (pair, xr, xa) in enumerate(pair_seqs):
        y_ref = preds[2 * idx]
        y_alt = preds[2 * idx + 1]
        ti_t = torch.as_tensor(pair.track_idx, device=device, dtype=torch.long)
        bi_t = torch.as_tensor(pair.exon_bins, device=device, dtype=torch.long)
        w_t = torch.as_tensor(pair.track_weights, device=device, dtype=torch.float32)

        rna_ref, _ = compute_pair_rna_and_adjoint(y_ref, ti_t, bi_t, w_t, untrans, need_grad=False)
        rna_alt, _ = compute_pair_rna_and_adjoint(y_alt, ti_t, bi_t, w_t, untrans, need_grad=False)
        s_hat = rna_alt - rna_ref
        signed = pair.sign_y * s_hat
        raw_margin = margin - signed
        loss_p = min(max(raw_margin, 0.0), cap)
        losses.append(loss_p)
        abs_s.append(abs(s_hat))
        if signed > 0.0:
            sign_ok += 1

        if raw_margin <= 0.0:
            n_succeeded += 1
        elif raw_margin >= cap:
            n_capped += 1
        else:
            # Active linear region: d/ds_hat clip(m - sign_y * s_hat, 0, c) = -sign_y
            _, g_ref = compute_pair_rna_and_adjoint(y_ref, ti_t, bi_t, w_t, untrans, need_grad=True)
            _, g_alt = compute_pair_rna_and_adjoint(y_alt, ti_t, bi_t, w_t, untrans, need_grad=True)
            w_pair = -pair.sign_y / float(n_valid)
            ti_sp_t = torch.as_tensor(sp_np[pair.track_idx], device=device, dtype=torch.long)
            bi_flip_t = torch.as_tensor(L_out - 1 - pair.exon_bins, device=device, dtype=torch.long)
            active_jobs.append((xr, xa, ti_t, ti_sp_t, bi_t, bi_flip_t, g_ref, g_alt, w_pair))

    del preds, all_seqs

    # Pass 2: exact sparse-adjoint trunk backward ONLY on active pairs
    for xr, xa, ti_t, ti_sp_t, bi_t, bi_flip_t, g_ref, g_alt, w_pair in active_jobs:
        if grad_batch_mode == "bs4":
            x4 = torch.stack(
                [xr, xa, dna.torch_rc(xr[None])[0], dna.torch_rc(xa[None])[0]], dim=0
            ).to(device=device, dtype=torch.float32)
            with torch.enable_grad():
                cov4 = model(x4, hi, di=model_di).coverage.float()
                c_ref_f = cov4[0].index_select(0, ti_t).index_select(1, bi_t)
                c_alt_f = cov4[1].index_select(0, ti_t).index_select(1, bi_t)
                c_ref_r = cov4[2].index_select(0, ti_sp_t).index_select(1, bi_flip_t)
                c_alt_r = cov4[3].index_select(0, ti_sp_t).index_select(1, bi_flip_t)
                scalar = (0.5 * w_pair) * (
                    (c_alt_f * g_alt).sum()
                    - (c_ref_f * g_ref).sum()
                    + (c_alt_r * g_alt).sum()
                    - (c_ref_r * g_ref).sum()
                )
                grads = torch.autograd.grad(scalar, trunk_params, allow_unused=True)
            g_flat = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).float().reshape(-1)
                    for g, p in zip(grads, trunk_params)
                ]
            )
            v_acc.add_(g_flat)
            del x4, cov4, scalar, grads, g_flat
        else:
            # bs2 mode: split forward and RC to halve peak VRAM
            for is_rc in (False, True):
                if not is_rc:
                    x2 = torch.stack([xr, xa], dim=0).to(device=device, dtype=torch.float32)
                    t_sel, b_sel = ti_t, bi_t
                else:
                    x2 = torch.stack(
                        [dna.torch_rc(xr[None])[0], dna.torch_rc(xa[None])[0]], dim=0
                    ).to(device=device, dtype=torch.float32)
                    t_sel, b_sel = ti_sp_t, bi_flip_t
                with torch.enable_grad():
                    cov2 = model(x2, hi, di=model_di).coverage.float()
                    c_ref = cov2[0].index_select(0, t_sel).index_select(1, b_sel)
                    c_alt = cov2[1].index_select(0, t_sel).index_select(1, b_sel)
                    scalar = (0.5 * w_pair) * ((c_alt * g_alt).sum() - (c_ref * g_ref).sum())
                    grads = torch.autograd.grad(scalar, trunk_params, allow_unused=True)
                g_flat = torch.cat(
                    [
                        (torch.zeros_like(p) if g is None else g).float().reshape(-1)
                        for g, p in zip(grads, trunk_params)
                    ]
                )
                v_acc.add_(g_flat)
                del x2, cov2, scalar, grads, g_flat

    stats = {
        "n_valid": n_valid,
        "n_active": len(active_jobs),
        "n_succeeded": n_succeeded,
        "n_capped": n_capped,
        "mean_loss": float(np.mean(losses)),
        "sign_agree": float(sign_ok / n_valid),
        "mean_abs_s": float(np.mean(abs_s)),
        "v_norm": float(v_acc.norm().item()),
    }
    return v_acc, stats


def evaluate_eqtl_pool_readonly(
    model: nn.Module,
    pairs: list[EqtlPair],
    pool: EqtlPairPool,
    untrans: UntransformSpec,
    sp_np: np.ndarray,
    device: torch.device,
    *,
    margin: float = 0.01,
    cap: float = 0.05,
    hi: int = 0,
    model_di=None,
    fwd_bs: int = 8,
) -> dict:
    """Read-only (no_grad) strict-fp32 evaluation of fold 1 distal eQTL pairs.
    Groups by (split, window) to share stored-window forward passes across pairs."""
    if not pairs:
        return {}
    t0 = time.time()
    sp_t = torch.as_tensor(sp_np, device=device, dtype=torch.long)

    # Group by (split, window) so each stored window is predicted ONCE
    by_win: dict[tuple[str, int], list[EqtlPair]] = {}
    for p in pairs:
        by_win.setdefault((p.split, p.window), []).append(p)
    win_keys = sorted(by_win.keys())

    s_hats = []
    afcs = []
    losses = []
    n_active = 0
    n_succeeded = 0
    n_capped = 0

    win_chunk = 4
    for ci in range(0, len(win_keys), win_chunk):
        chunk_keys = win_keys[ci : ci + win_chunk]
        seq_list: list[torch.Tensor] = []
        win_entries = []
        for sp, wi in chunk_keys:
            x_stored = pool.get_sequence(sp, wi)
            idx_stored = len(seq_list)
            seq_list.append(x_stored)
            # Deduplicate unique (pos, ref, alt) within this window
            var_map: dict[tuple[int, str, str], tuple[int, bool]] = {}
            p_entries = []
            for p in by_win[(sp, wi)]:
                vk = (p.i0, p.ref, p.alt)
                if vk not in var_map:
                    r_idx, a_idx = BASE.get(p.ref), BASE.get(p.alt)
                    if r_idx is None or a_idx is None:
                        continue
                    if x_stored[r_idx, p.i0] == 1:
                        x_oth = x_stored.clone()
                        x_oth[:, p.i0] = 0
                        x_oth[a_idx, p.i0] = 1
                        var_map[vk] = (len(seq_list), False)
                        seq_list.append(x_oth)
                    elif x_stored[a_idx, p.i0] == 1:
                        x_oth = x_stored.clone()
                        x_oth[:, p.i0] = 0
                        x_oth[r_idx, p.i0] = 1
                        var_map[vk] = (len(seq_list), True)
                        seq_list.append(x_oth)
                    else:
                        continue
                idx_oth, stored_is_alt = var_map[vk]
                p_entries.append((p, idx_oth, stored_is_alt))
            win_entries.append((idx_stored, p_entries))

        preds = predict_rc_batch(
            model, seq_list, sp_t, device, hi=hi, model_di=model_di, bs=fwd_bs
        )
        for idx_stored, p_entries in win_entries:
            y_stored = preds[idx_stored]
            for p, idx_oth, stored_is_alt in p_entries:
                y_ref = preds[idx_oth] if stored_is_alt else y_stored
                y_alt = y_stored if stored_is_alt else preds[idx_oth]
                ti_t = torch.as_tensor(p.track_idx, device=device, dtype=torch.long)
                bi_t = torch.as_tensor(p.exon_bins, device=device, dtype=torch.long)
                w_t = torch.as_tensor(p.track_weights, device=device, dtype=torch.float32)
                rna_ref, _ = compute_pair_rna_and_adjoint(y_ref, ti_t, bi_t, w_t, untrans, need_grad=False)
                rna_alt, _ = compute_pair_rna_and_adjoint(y_alt, ti_t, bi_t, w_t, untrans, need_grad=False)
                sh = rna_alt - rna_ref
                s_hats.append(sh)
                afcs.append(p.afc_mean)
                signed = p.sign_y * sh
                raw_m = margin - signed
                losses.append(min(max(raw_m, 0.0), cap))
                if raw_m <= 0.0:
                    n_succeeded += 1
                elif raw_m >= cap:
                    n_capped += 1
                else:
                    n_active += 1
        del preds, seq_list

    s_arr = np.asarray(s_hats, dtype=np.float64)
    y_arr = np.asarray(afcs, dtype=np.float64)
    n = len(s_arr)
    sign_agree = float(np.mean(np.sign(s_arr) == np.sign(y_arr))) if n else float("nan")
    # Rank Spearman (no scipy dependency needed, exact on no-tie float64)
    if n >= 3 and np.std(s_arr) > 0 and np.std(y_arr) > 0:
        rx = pd.Series(s_arr).rank().to_numpy(np.float64, copy=True)
        ry = pd.Series(y_arr).rank().to_numpy(np.float64, copy=True)
        rx = rx - rx.mean()
        ry = ry - ry.mean()
        spearman = float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-30))
    else:
        spearman = float("nan")

    return {
        "n_pairs": n,
        "sign_agree": sign_agree,
        "spearman": spearman,
        "l_margin": float(np.mean(losses)) if n else float("nan"),
        "active_frac": float(n_active / n) if n else float("nan"),
        "succeeded_frac": float(n_succeeded / n) if n else float("nan"),
        "capped_frac": float(n_capped / n) if n else float("nan"),
        "mean_abs_s": float(np.mean(np.abs(s_arr))) if n else float("nan"),
        "elapsed_s": round(time.time() - t0, 2),
    }


# -- Online Controller wired into SeqNNModule --------------------------------------


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    na, nb = a64.norm(), b64.norm()
    if float(na) == 0.0 or float(nb) == 0.0:
        return float("nan")
    return float((a64 @ b64) / (na * nb))


class EqtlMWNController:
    """Manages MetaWeightNet, AdamW optimizer, bi-level L_margin updates, and diagnostics."""

    def __init__(
        self,
        config: dict,
        model: nn.Module,
        train_dataset,
        eval_dataset,
        train_params: dict,
        device: torch.device,
        out_dir: str | None,
    ):
        self.cfg = dict(config)
        self.device = device
        self.out_dir = out_dir
        self.di = int(self.cfg.get("dataset", 0))
        self.warmup_epochs = int(self.cfg.get("warmup_epochs", 1))
        self.meta_every_steps = int(self.cfg.get("meta_every_steps", 80))
        self.meta_pairs = int(self.cfg.get("meta_pairs", 16))
        self.margin = float(self.cfg.get("margin", 0.01))
        self.cap = float(self.cfg.get("cap", 0.05))
        self.ema_beta = float(self.cfg.get("ema_beta", 0.8))
        self.eps_rel = float(self.cfg.get("eps_rel", 1e-4))
        self.mwn_lr = float(self.cfg.get("mwn_lr", 1e-3))
        self.mwn_wd = float(self.cfg.get("mwn_wd", 1e-4))
        self.mwn_clipnorm = float(self.cfg.get("mwn_clipnorm", 1.0))
        self.bin_factor = int(self.cfg.get("bin_factor", 4))
        self.fwd_bs = int(self.cfg.get("eqtl_fwd_bs", 4))
        self.val_fwd_bs = int(self.cfg.get("val_eqtl_fwd_bs", 8))
        self.grad_batch_mode = str(self.cfg.get("eqtl_grad_batch_mode", "bs4_direct"))
        self.fdcheck_steps = int(self.cfg.get("fdcheck_steps", 1))
        self.require_ieee_triton = bool(self.cfg.get("require_ieee_triton", True))
        self.eval_fold1_eqtl = bool(self.cfg.get("eval_fold1_eqtl", True))
        self.eval_fold1_eqtl_every = int(self.cfg.get("eval_fold1_eqtl_every", 1))
        self.seed = int(self.cfg.get("seed", train_params.get("seed", 1)))

        targets_df = getattr(train_dataset, "targets_df", None)
        num_targets = int(train_dataset.num_targets)
        group_ids, group_names = build_track_group_ids(targets_df, num_targets)
        self.group_names = group_names
        self.group_ids_t = torch.as_tensor(group_ids, device=device, dtype=torch.long)

        # Assay-level partition for diagnostic logging
        if targets_df is not None and "assay" in targets_df.columns and len(targets_df) == num_targets:
            assays = targets_df["assay"].astype(str).tolist()
        else:
            assays = ["all"] * num_targets
        self.assay_names = sorted(set(assays))
        a2i = {a: i for i, a in enumerate(self.assay_names)}
        self.assay_ids_t = torch.as_tensor([a2i[a] for a in assays], device=device, dtype=torch.long)

        # Infer trunk output channels from head_cov[self.di]
        head0 = model.heads_cov[self.di]
        trunk_channels = self._infer_trunk_channels(head0, self.cfg.get("trunk_channels"))

        # Seed MWN init deterministically without perturbing global RNG
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 1337)
            self.mwn = MetaWeightNet(
                trunk_channels=trunk_channels,
                track_group_ids=group_ids,
                trunk_bottleneck=int(self.cfg.get("trunk_bottleneck", 32)),
                assay_emb_dim=int(self.cfg.get("assay_emb_dim", 8)),
                hidden_dim=int(self.cfg.get("hidden_dim", 64)),
                max_weight=float(self.cfg.get("max_weight", 4.0)),
                bin_factor=self.bin_factor,
                loss_eps=float(self.cfg.get("loss_eps", 1e-4)),
                act_name=str(self.cfg.get("act_name", "silu")),
                chunk_t=int(self.cfg.get("chunk_t", 64)),
            ).to(device)
        self.mwn_opt = torch.optim.AdamW(
            self.mwn.parameters(), lr=self.mwn_lr, weight_decay=self.mwn_wd
        )

        # Trunk parameter flat helper + unweighted eager coverage loss for delta
        self.trunk_params = get_trunk_params(model)
        self.fp = FlatParams(self.trunk_params)
        self.eager_loss_fn = self._build_eager_loss_fn(train_params)

        # eQTL pool & untransform spec
        seq_data_dir = str(self.cfg.get("seq_data_dir") or train_dataset.data_dir)
        self.pool = EqtlPairPool(
            pairs_tsv=str(self.cfg["pairs_tsv"]),
            genes_bed=str(self.cfg["genes_bed"]),
            seq_data_dir=seq_data_dir,
            targets_df=targets_df,
            train_splits=tuple(self.cfg.get("train_splits", [f"fold{i}" for i in range(2, 10)])),
            val_split=str(self.cfg.get("val_split", "fold1")),
            excluded_splits=tuple(self.cfg.get("excluded_splits", ["fold0"])),
            min_context_bp=int(self.cfg.get("min_context_bp", 196_608)),
            pool_width=int(train_dataset.pool_width),
            target_length=int(train_dataset.target_length),
            bin_offset=int(getattr(train_dataset, "bin_offset", 0)),
        )
        self.untrans = UntransformSpec(targets_df, device)
        self.sp_np = np.asarray(train_dataset.strand_pair, dtype=np.int64)

        # Read-only fold 1 diagnostic region labels (NEVER fed into MWN!)
        self.diag_classes: list[str] = []
        self.diag_labels_32: np.ndarray | None = None
        self.eval_example_rows = getattr(eval_dataset, "example_rows", None)
        diag_npz = self.cfg.get("diag_fold1_npz")
        if diag_npz and os.path.exists(diag_npz):
            z = np.load(diag_npz, allow_pickle=False)
            self.diag_labels_32 = z["labels_32"]  # (N_fold1, L_32) uint8
            self.diag_classes = [str(c) for c in z["classes"].tolist()]

        # Stateful counters & RNG (saved in last.ckpt for clean resume)
        self.rng = np.random.default_rng(self.seed + 2026)
        self.hg38_steps = 0
        self.active_hg38_steps = 0
        self.meta_steps = 0
        self.v_ema: torch.Tensor | None = None

        # Per-epoch streaming accumulators (training weights & read-only fold 1 diag)
        self._reset_train_accum()
        self._reset_val_diag_accum()

        if self.out_dir is not None:
            meta_info = {
                "trunk_channels": trunk_channels,
                "mwn_param_count": sum(p.numel() for p in self.mwn.parameters()),
                "trunk_param_count": self.fp.total,
                "n_train_eqtl_pairs": len(self.pool.train_pairs),
                "n_val_eqtl_pairs": len(self.pool.val_pairs),
                "group_names": self.group_names,
                "assay_names": self.assay_names,
                "diag_classes": self.diag_classes,
                "config": self.cfg,
            }
            with open(os.path.join(self.out_dir, "mwn_setup.json"), "w") as f:
                json.dump(meta_info, f, indent=2)

    @staticmethod
    def _infer_trunk_channels(head: nn.Module, override) -> int:
        if override is not None:
            return int(override)
        for m in head.modules():
            if isinstance(m, nn.Conv1d):
                return int(m.in_channels)
            if isinstance(m, nn.Linear):
                return int(m.in_features)
        raise ValueError("Cannot infer trunk_channels from head; pass eqtl_mwn.trunk_channels")

    @staticmethod
    def _build_eager_loss_fn(p: dict) -> nn.Module:
        from baskerville.lightning import science  # noqa: PLC0415

        return science.build_loss_fn(p)

    # -- streaming diagnostics -----------------------------------------------------

    def _reset_train_accum(self) -> None:
        self._tr_n = 0
        self._tr_sum = 0.0
        self._tr_sum2 = 0.0
        self._tr_lo = 0
        self._tr_hi = 0
        self._tr_min = float("inf")
        self._tr_max = float("-inf")
        self._tr_track_sum = torch.zeros(self.mwn.num_targets, device=self.device, dtype=torch.float64)
        self._tr_track_sum2 = torch.zeros(self.mwn.num_targets, device=self.device, dtype=torch.float64)
        self._tr_track_n = 0

    def _reset_val_diag_accum(self) -> None:
        self._val_win_cursor = 0
        if self.diag_classes:
            C = len(self.diag_classes)
            A = len(self.assay_names)
            self._val_reg_sum = np.zeros((C, A), dtype=np.float64)
            self._val_reg_cnt = np.zeros((C, A), dtype=np.float64)
            self._val_w_sum = 0.0
            self._val_w_sum2 = 0.0
            self._val_w_n = 0

    @torch.no_grad()
    def record_train_weights(self, w_128: torch.Tensor) -> None:
        """Record streaming stats of batch-normalized MWN weights (B, T, L_128)."""
        wf = w_128.detach().float()
        B, T, L = wf.shape
        n = B * T * L
        self._tr_n += n
        self._tr_sum += float(wf.sum().double().item())
        self._tr_sum2 += float((wf * wf).sum().double().item())
        self._tr_lo += int((wf < 0.30).sum().item())
        self._tr_hi += int((wf > 3.50).sum().item())
        self._tr_min = min(self._tr_min, float(wf.min().item()))
        self._tr_max = max(self._tr_max, float(wf.max().item()))
        self._tr_track_sum.add_(wf.double().sum(dim=(0, 2)))
        self._tr_track_sum2.add_((wf.double() ** 2).sum(dim=(0, 2)))
        self._tr_track_n += B * L

    @torch.no_grad()
    def record_val_diag_batch(
        self, h_trunk: torch.Tensor, y_pred: torch.Tensor, y_true: torch.Tensor
    ) -> None:
        """Accumulate read-only fold 1 diagnostic region x assay MWN weights during _validate."""
        if self.diag_labels_32 is None:
            return
        B = h_trunk.shape[0]
        with torch.autocast(device_type=self.device.type, enabled=False):
            h_128, ll_128, lt_128 = self.mwn.extract_features(h_trunk, y_pred, y_true)
            w_128 = self.mwn(h_128, ll_128, lt_128).float()  # (B, T, L_128)
        self._val_w_sum += float(w_128.sum().double().item())
        self._val_w_sum2 += float((w_128 * w_128).sum().double().item())
        self._val_w_n += w_128.numel()

        # Average w_128 per assay -> (B, A, L_128)
        A = len(self.assay_names)
        C = len(self.diag_classes)
        L_128 = w_128.shape[-1]
        w_assay = torch.zeros((B, A, L_128), device=self.device, dtype=torch.float64)
        a_counts = np.zeros(A, dtype=np.float64)
        for ai in range(A):
            mask = self.assay_ids_t == ai
            cnt = int(mask.sum().item())
            a_counts[ai] = cnt
            if cnt > 0:
                w_assay[:, ai, :] = w_128[:, mask, :].double().mean(dim=1)

        # Fetch precomputed 32 bp diagnostic region labels for these fold 1 windows
        idxs = np.arange(self._val_win_cursor, self._val_win_cursor + B)
        if self.eval_example_rows is not None:
            idxs = self.eval_example_rows[idxs]
        self._val_win_cursor += B
        if idxs.max() >= len(self.diag_labels_32):
            return
        lbl_32 = torch.as_tensor(
            self.diag_labels_32[idxs], device=self.device, dtype=torch.long
        )  # (B, L_32)
        # Convert to 128 bp per-class 32bp-bin counts: (B, L_128, C) in {0..4}
        oh = torch.nn.functional.one_hot(lbl_32, C).to(torch.float64)  # (B, L_32, C)
        if self.bin_factor > 1:
            oh = oh.unflatten(1, (L_128, self.bin_factor)).sum(dim=2)  # (B, L_128, C)
        # Sum over B and L_128: (C, A)
        reg_sum = torch.einsum("bal,blc->ca", w_assay, oh).cpu().numpy()
        reg_cnt = oh.sum(dim=(0, 1)).cpu().numpy()[:, None] * np.ones((1, A), dtype=np.float64)
        self._val_reg_sum += reg_sum
        self._val_reg_cnt += reg_cnt

    # -- training step interface ---------------------------------------------------

    def is_active_epoch(self, epoch: int) -> bool:
        return epoch >= self.warmup_epochs

    def due(self, di: int, epoch: int) -> bool:
        if di != self.di or epoch < self.warmup_epochs:
            return False
        return (self.active_hg38_steps % self.meta_every_steps) == 0

    @torch.no_grad()
    def compute_train_bin_weights(
        self,
        h_trunk: torch.Tensor,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        epoch: int,
    ) -> torch.Tensor | None:
        """Compute detached (B, T, L_32) MWN weights for hg38 training batch (mean == 1.0)."""
        self.hg38_steps += 1
        if epoch < self.warmup_epochs:
            return None
        self.active_hg38_steps += 1
        with torch.autocast(device_type=self.device.type, enabled=False):
            h_128, ll_128, lt_128 = self.mwn.extract_features(h_trunk, y_pred, y_true)
            w_128 = self.mwn(h_128, ll_128, lt_128)  # (B, T, L_128), exact mean == 1.0
        self.record_train_weights(w_128)
        if self.bin_factor > 1:
            return w_128.repeat_interleave(self.bin_factor, dim=-1).detach()
        return w_128.detach()

    def meta_update(
        self,
        module,
        x: torch.Tensor,
        y: torch.Tensor,
        epoch: int,
        global_step: int,
    ) -> dict:
        """Run one first-order bi-level meta-update of MWN parameters phi."""
        t0 = time.time()
        model = module.model
        was_training = model.training
        model.eval()

        # Sample V folds 2-9 pairs (without replacement within step)
        n_pool = len(self.pool.train_pairs)
        k_sample = min(self.meta_pairs, n_pool)
        choice = self.rng.choice(n_pool, size=k_sample, replace=False)
        sampled = [self.pool.train_pairs[int(i)] for i in choice]

        dev_type = self.device.type
        fd_rel_diff = float("nan")
        fd_half_cos = float("nan")
        cos_v_ema = float("nan")
        meta_loss_val = float("nan")
        w_std = float("nan")
        w_ess = float("nan")
        mwn_grad_norm = float("nan")
        skipped_zero_v = 0

        try:
            with strict_fp32_context(dev_type, require_ieee_triton=self.require_ieee_triton):
                # 1. Compute v_eQTL = d L_margin / d theta_trunk
                v_raw, eqtl_stats = compute_l_margin_trunk_grad(
                    model,
                    self.trunk_params,
                    sampled,
                    self.pool,
                    self.untrans,
                    self.sp_np,
                    self.device,
                    margin=self.margin,
                    cap=self.cap,
                    hi=self.di,
                    model_di=module.model_di,
                    fwd_bs=self.fwd_bs,
                    grad_batch_mode=self.grad_batch_mode,
                )

                v_norm = float(v_raw.norm().item())
                if v_norm > 0.0 and math.isfinite(v_norm):
                    v_unit = v_raw / v_norm
                    if self.v_ema is None:
                        self.v_ema = v_unit.clone()
                    else:
                        cos_v_ema = _cosine(v_unit, self.v_ema)
                        self.v_ema.mul_(self.ema_beta).add_(v_unit, alpha=1.0 - self.ema_beta)
                    v_dir = self.v_ema
                elif self.v_ema is not None and float(self.v_ema.norm().item()) > 0.0:
                    skipped_zero_v = 1
                    v_dir = self.v_ema
                else:
                    skipped_zero_v = 1
                    v_dir = None

                if v_dir is not None and float(v_dir.norm().item()) > 0.0:
                    # 2. Current hg38 batch forward + delta + central FD JVP
                    x_fp32 = x.float()
                    y_fp32 = y.float()
                    with torch.no_grad():
                        yh0, h0 = model(x_fp32, self.di, di=module.model_di, return_trunk=True)
                        cov0 = yh0.coverage.float()
                    delta = output_delta(
                        self.eager_loss_fn, cov0, y_fp32, module.target_w[self.di]
                    )
                    theta0 = self.fp.flat()
                    eps = eps_for(theta0, v_dir, self.eps_rel)
                    jv = fd_jvp(
                        lambda: model(x_fp32, self.di, di=module.model_di).coverage,
                        self.fp,
                        theta0,
                        v_dir,
                        eps,
                    )
                    s_32 = delta * jv  # (B, T, L_32)

                    # Optional fdcheck on first fdcheck_steps meta-steps
                    if self.meta_steps < self.fdcheck_steps:
                        # Check sum(s_32) == g_batch . v_dir AND eps vs eps/2 cosine
                        with torch.enable_grad():
                            cov_chk = model(x_fp32, self.di, di=module.model_di).coverage.float()
                            loss_chk = self.eager_loss_fn(
                                cov_chk, y_fp32, module.target_w[self.di]
                            )
                            g_chk = torch.autograd.grad(
                                loss_chk, self.trunk_params, allow_unused=True
                            )
                        g_flat = torch.cat(
                            [
                                (torch.zeros_like(p) if g is None else g).float().reshape(-1)
                                for g, p in zip(g_chk, self.trunk_params)
                            ]
                        )
                        gv = float(g_flat.double() @ v_dir.double())
                        ss = float(s_32.double().sum().item())
                        fd_rel_diff = abs(ss - gv) / max(abs(gv), 1e-30)
                        jv_half = fd_jvp(
                            lambda: model(x_fp32, self.di, di=module.model_di).coverage,
                            self.fp,
                            theta0,
                            v_dir,
                            0.5 * eps,
                        )
                        fd_half_cos = _cosine(jv.reshape(-1), jv_half.reshape(-1))
                        del cov_chk, loss_chk, g_chk, g_flat, jv_half

                    if self.bin_factor > 1:
                        s_128 = s_32.unflatten(-1, (-1, self.bin_factor)).sum(-1)
                    else:
                        s_128 = s_32

                    # 3. Extract detached features & update MWN parameters phi via AdamW
                    h_128, ll_128, lt_128 = self.mwn.extract_features(h0, cov0, y_fp32)
                    self.mwn_opt.zero_grad()
                    meta_loss_val, w_128 = self.mwn.meta_backward(
                        h_128, ll_128, lt_128, s_128, normalize_s=True
                    )
                    mwn_grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.mwn.parameters(), max_norm=self.mwn_clipnorm
                        ).item()
                    )
                    self.mwn_opt.step()
                    w_std = float(w_128.std().item())
                    w_ess = float(1.0 / (w_128.double().pow(2).mean().item() + 1e-30))
                    del yh0, h0, cov0, delta, theta0, jv, s_32, s_128, h_128, ll_128, lt_128, w_128
        finally:
            model.train(was_training)

        self.meta_steps += 1
        dt = time.time() - t0
        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "hg38_step": self.hg38_steps,
            "meta_step": self.meta_steps,
            "skipped_zero_v": skipped_zero_v,
            "n_valid": eqtl_stats["n_valid"],
            "n_active": eqtl_stats["n_active"],
            "n_succeeded": eqtl_stats["n_succeeded"],
            "n_capped": eqtl_stats["n_capped"],
            "eqtl_loss": eqtl_stats["mean_loss"],
            "eqtl_sign_agree": eqtl_stats["sign_agree"],
            "eqtl_mean_abs_s": eqtl_stats["mean_abs_s"],
            "v_norm": eqtl_stats["v_norm"],
            "cos_v_ema": cos_v_ema,
            "meta_loss": meta_loss_val,
            "mwn_grad_norm": mwn_grad_norm,
            "w_std": w_std,
            "w_ess": w_ess,
            "fd_rel_diff": fd_rel_diff,
            "fd_half_cos": fd_half_cos,
            "dt_s": round(dt, 3),
        }
        if self.out_dir is not None:
            self._append_tsv(os.path.join(self.out_dir, "mwn_meta_steps.tsv"), rec)
        return rec

    # -- epoch end logging & snapshots ---------------------------------------------

    def on_epoch_end(self, module, epoch: int, improved: bool, is_periodic: bool) -> None:
        """Flush streaming train weight stats, fold 1 diagnostic region stats,
        run read-only fold 1 eQTL monitor, and save MWN snapshots."""
        if self.out_dir is None:
            self._reset_train_accum()
            self._reset_val_diag_accum()
            return

        # 1. Training-epoch MWN weight summary
        if self._tr_n > 0:
            mean_w = self._tr_sum / self._tr_n
            mean_w2 = self._tr_sum2 / self._tr_n
            std_w = math.sqrt(max(mean_w2 - mean_w * mean_w, 0.0))
            ess = (mean_w * mean_w) / max(mean_w2, 1e-30)
            frac_lo = self._tr_lo / self._tr_n
            frac_hi = self._tr_hi / self._tr_n
            t_means = (self._tr_track_sum / max(self._tr_track_n, 1)).cpu().numpy()
        else:
            mean_w, std_w, ess, frac_lo, frac_hi = 1.0, 0.0, 1.0, 0.0, 0.0
            self._tr_min, self._tr_max = 1.0, 1.0
            t_means = np.ones(self.mwn.num_targets, dtype=np.float64)

        row = {
            "epoch": epoch,
            "meta_steps": self.meta_steps,
            "mean_w": round(mean_w, 6),
            "std_w": round(std_w, 6),
            "ess": round(ess, 6),
            "min_w": round(self._tr_min, 6),
            "max_w": round(self._tr_max, 6),
            "frac_lt_0p30": round(frac_lo, 6),
            "frac_gt_3p50": round(frac_hi, 6),
        }
        assay_ids_np = self.assay_ids_t.cpu().numpy()
        for ai, aname in enumerate(self.assay_names):
            m = assay_ids_np == ai
            row[f"assay_{aname}"] = round(float(t_means[m].mean()) if m.any() else float("nan"), 6)
        group_ids_np = self.group_ids_t.cpu().numpy()
        for gi, gname in enumerate(self.group_names):
            m = group_ids_np == gi
            row[f"group_{gname}"] = round(float(t_means[m].mean()) if m.any() else float("nan"), 6)
        self._append_tsv(os.path.join(self.out_dir, "mwn_epoch_stats.tsv"), row)

        # 2. Read-only fold 1 diagnostic region x assay weights
        if self.diag_labels_32 is not None and self._val_w_n > 0:
            v_mean = self._val_w_sum / self._val_w_n
            v_mean2 = self._val_w_sum2 / self._val_w_n
            v_std = math.sqrt(max(v_mean2 - v_mean * v_mean, 0.0))
            v_ess = (v_mean * v_mean) / max(v_mean2, 1e-30)
            reg_row = {
                "epoch": epoch,
                "val_mean_w": round(v_mean, 6),
                "val_std_w": round(v_std, 6),
                "val_ess": round(v_ess, 6),
            }
            # Overall per region class (track-weighted across assays)
            a_weights = np.array([(assay_ids_np == ai).sum() for ai in range(len(self.assay_names))], dtype=np.float64)
            a_weights /= max(a_weights.sum(), 1.0)
            for ci, cname in enumerate(self.diag_classes):
                cnt = self._val_reg_cnt[ci]
                means_a = np.where(cnt > 0, self._val_reg_sum[ci] / np.maximum(cnt, 1.0), np.nan)
                reg_row[f"reg_{cname}"] = round(float(np.nansum(means_a * a_weights)), 6)
                for ai, aname in enumerate(self.assay_names):
                    reg_row[f"reg_{cname}_{aname}"] = round(float(means_a[ai]), 6)
            self._append_tsv(os.path.join(self.out_dir, "mwn_diag_regions.tsv"), reg_row)

        # 3. Read-only fold 1 distal eQTL monitor (model is already in eval mode at epoch end!)
        run_f1 = (
            self.eval_fold1_eqtl
            and bool(self.pool.val_pairs)
            and (
                epoch == 0
                or epoch == module.train_epochs_max - 1
                or (epoch % max(self.eval_fold1_eqtl_every, 1) == 0)
            )
        )
        if run_f1:
            with strict_fp32_context(self.device.type, require_ieee_triton=self.require_ieee_triton):
                f1_stats = evaluate_eqtl_pool_readonly(
                    module.model,
                    self.pool.val_pairs,
                    self.pool,
                    self.untrans,
                    self.sp_np,
                    self.device,
                    margin=self.margin,
                    cap=self.cap,
                    hi=self.di,
                    model_di=module.model_di,
                    fwd_bs=self.val_fwd_bs,
                )
            f1_row = {"epoch": epoch, **f1_stats}
            self._append_tsv(os.path.join(self.out_dir, "mwn_fold1_eqtl.tsv"), f1_row)

        # 4. Save standalone MWN snapshot for post-hoc inspection
        self._atomic_save_mwn(os.path.join(self.out_dir, "mwn_last.pt"))
        if improved:
            self._atomic_save_mwn(os.path.join(self.out_dir, "mwn_best.pt"))
        if is_periodic:
            self._atomic_save_mwn(os.path.join(self.out_dir, f"mwn_ep{epoch}.pt"))

        self._reset_train_accum()
        self._reset_val_diag_accum()

    def _atomic_save_mwn(self, path: str) -> None:
        tmp = f"{path}.tmp"
        torch.save(
            {
                "mwn": self.mwn.state_dict(),
                "config": self.cfg,
                "group_names": self.group_names,
                "assay_names": self.assay_names,
            },
            tmp,
        )
        os.replace(tmp, path)

    @staticmethod
    def _append_tsv(path: str, row: dict) -> None:
        new = not os.path.exists(path)
        cols = list(row.keys())
        with open(path, "a") as f:
            if new:
                f.write("\t".join(cols) + "\n")
            f.write("\t".join(str(row[c]) for c in cols) + "\n")

    # -- checkpoint state_dict / load_state_dict -----------------------------------

    def state_dict(self) -> dict:
        return {
            "mwn": self.mwn.state_dict(),
            "mwn_opt": self.mwn_opt.state_dict(),
            "v_ema": None if self.v_ema is None else self.v_ema.detach().cpu(),
            "hg38_steps": self.hg38_steps,
            "active_hg38_steps": self.active_hg38_steps,
            "meta_steps": self.meta_steps,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        self.mwn.load_state_dict(state["mwn"])
        self.mwn_opt.load_state_dict(state["mwn_opt"])
        v = state.get("v_ema")
        self.v_ema = None if v is None else v.to(device=self.device, dtype=torch.float32)
        self.hg38_steps = int(state["hg38_steps"])
        self.active_hg38_steps = int(state.get("active_hg38_steps", 0))
        self.meta_steps = int(state["meta_steps"])
        self.rng.bit_generator.state = state["rng_state"]
