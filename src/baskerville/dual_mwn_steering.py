"""Stabilized Online Assay-Split Dual-Steered Annotation-Input Meta-Weight-Net
(Stage 3B, Round 10 Proposal 3) for `hound_train_pl`.

Design invariants (all enforced by runtime assertions):
  1. Zero test-fold (`fold0`) and CRISPRi leakage:
     - `train_ds` contains strictly `folds 2..9` (never `fold0` or `fold1`).
     - `steer_ds` contains strictly `fold1` (`RS.check_valid_fold`), used ONLY for `v_qmap`.
     - eQTL pairs are strictly `folds 2..9` `PIP >= 0.9` (never `fold0` or `fold1`).
  2. Strictly zero `Y`/`loss` inputs and zero `h_trunk` inputs:
     - `AssaySplitAnnotMWN` takes ONLY the 18 static 128 bp Proposal 2 genomic features +
       assay-group embedding (`mwn_nonchip` for the 9 non-ChIP groups, `mwn_chip` for the
       8 ChIP groups — strict mathematical isolation between ChIP and non-ChIP routing!).
  3. Exact stabilization (NO loss-scale fixing):
     - Per-assay-family zero-centered logits `z_c = z - mean(z)` ->
       `w_raw = exp(ln(2) * tanh(z_c)) in [0.5, 2.0]` -> plain per-assay `mean(w) = 1.0`
       on non-lowmap bins (exact corpus-wide normalization over all folds 2..9 training
       windows after each refresh!) -> strict `lowmap = 0.10`, `mm10` unweighted (`1.0`).
     - Weights multiply `PoissonTreeLoss` ONLY (`QmapCrossTrackLoss` stays unweighted).
  4. Mandatory `(u_cov, v_self)` 2-pass float64 modified Gram-Schmidt orthogonalization
     on BOTH steering directions, asserting `|cos| <= 1e-6` in float32 before FD `Jv`.
  5. Mandatory Checker `e2257a45` assay-split guardrail:
     - `v_qmap_clean` (`fold1` `val_genevar_qmap`, `V = 256` windows) steers ONLY non-ChIP
       groups (`rna`, `rna3`, `cage`, `dnase`, `atac`).
     - `v_eqtl_clean` (`folds 2..9` `PIP >= 0.9` Pool 3 `eqtl_p3_lm01`, `V = 1,024`
       pairs/refresh + EMA `beta = 0.70`, re-orthogonalized) steers ONLY ChIP groups (`chip`).
     - Separate RMS normalization of `s_qmap` (non-ChIP) and `s_eqtl` (ChIP).
  6. Schedule-Free AdamW hygiene:
     - Outer-loop refresh runs strictly at `opt.eval()` + `model.eval()`, restoring exact
       `theta0`, model buffers, RNG state, and TF32 flags before inner training resumes.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from baskerville import dataset, dna, metrics, per_bin_scoring as PB, region_steering as RS
from baskerville.types import BatchData

LN2 = math.log(2.0)
BIN128 = 4  # 4 x 32 bp = 128 bp
ASSAY_NAMES = ("rna", "rna3", "cage", "dnase", "atac", "chip")
BIN8_CLASSES = ("lowmap", "dELS", "pELS", "PLS", "other_cCRE", "gene_var", "gene_const", "other")
BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


# -- Pure math helpers (unit-tested independently) ---------------------------------


def det_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def cos_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    na = float(a64.norm().item())
    nb = float(b64.norm().item())
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float(torch.dot(a64, b64).item() / (na * nb))


def ortho_basis_f64(vecs: list[torch.Tensor], eps: float = 1e-12) -> list[torch.Tensor]:
    """Two-pass float64 modified Gram-Schmidt orthonormal basis."""
    basis: list[torch.Tensor] = []
    for v in vecs:
        u = v.double().clone()
        for _ in range(2):
            for e in basis:
                u.sub_(e, alpha=float(torch.dot(u, e).item()))
        n = float(u.norm().item())
        if n > eps:
            basis.append(u / n)
    return basis


def project_orth_f64(
    v: torch.Tensor,
    axes: list[torch.Tensor],
    max_cos_tol: float = 1e-6,
) -> tuple[torch.Tensor, list[float]]:
    """Project `v` strictly orthogonal to `span(axes)` in float64 (2-pass MGS),
    return unit-norm float32 tensor and verified float32 |cos| against each axis."""
    basis = ortho_basis_f64(axes)
    u = v.double().clone()
    for _ in range(2):
        for e in basis:
            u.sub_(e, alpha=float(torch.dot(u, e).item()))
    n = float(u.norm().item())
    if n < 1e-12:
        raise RuntimeError("project_orth_f64: zero residual after orthogonalization!")
    u = u / n
    out32 = u.float()
    out32 = out32 / out32.norm().clamp_min(1e-30)

    # Check float32 orthogonality; if cast rounding drifted, polish once in float64
    abs_cos = [abs(cos_f64(out32, ax)) for ax in axes]
    if max(abs_cos, default=0.0) > 1e-7:
        u2 = out32.double()
        for _ in range(2):
            for e in basis:
                u2.sub_(e, alpha=float(torch.dot(u2, e).item()))
        out32 = (u2 / u2.norm().clamp_min(1e-30)).float()
        out32 = out32 / out32.norm().clamp_min(1e-30)
        abs_cos = [abs(cos_f64(out32, ax)) for ax in axes]

    if max(abs_cos, default=0.0) > max_cos_tol:
        raise RuntimeError(
            f"Orthogonality assertion failed: max |cos| = {max(abs_cos):.2e} > {max_cos_tol:.2e} ({abs_cos})"
        )
    return out32, abs_cos


def stabilize_weights(
    z: torch.Tensor,
    non_lowmap: torch.Tensor,
    group_to_assay: torch.Tensor,
    group_counts: torch.Tensor,
    lowmap_val: float = 0.1,
    n_assays: int = len(ASSAY_NAMES),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable stabilization for MWN training:
    per-assay zero-center -> w_raw = exp(ln(2)*tanh(z_c)) in [0.5, 2.0] ->
    plain per-assay mean(w) = 1.0 on non-lowmap bins -> lowmap = 0.10."""
    m = non_lowmap.float().unsqueeze(1)
    gc = group_counts.float().unsqueeze(0)
    w_cell = m * gc

    w_norm = torch.empty_like(z)
    sat_num = torch.zeros((), device=z.device, dtype=z.dtype)
    sat_den = torch.zeros((), device=z.device, dtype=z.dtype)

    for a_idx in range(n_assays):
        g_mask = group_to_assay == a_idx
        if not g_mask.any():
            continue
        za = z[:, g_mask]
        wa = w_cell[:, g_mask]
        den = wa.sum().clamp_min(1e-12)
        mean_z = (za * wa).sum() / den
        zc_a = za - mean_z
        th = torch.tanh(zc_a)
        sat_num = sat_num + ((th.abs() > 0.95).float() * wa).sum()
        sat_den = sat_den + den
        w_raw_a = torch.exp(LN2 * th)
        mean_w = (w_raw_a * wa).sum() / den
        w_norm[:, g_mask] = w_raw_a / mean_w.clamp_min(1e-8)

    w_out = torch.where(
        non_lowmap.unsqueeze(1), w_norm, torch.full_like(w_norm, lowmap_val)
    )
    sat_frac = sat_num / sat_den.clamp_min(1e-12)
    return w_out, sat_frac


def apply_corpus_stabilization(
    z: torch.Tensor,
    non_lowmap: torch.Tensor,
    group_to_assay: torch.Tensor,
    corpus_mean_z: torch.Tensor,
    corpus_mean_w: torch.Tensor,
    lowmap_val: float = 0.1,
) -> torch.Tensor:
    """Apply frozen exact corpus-wide (mean_z, mean_w) stabilization to logits z (..., G).
    Guarantees zero batch-composition jitter and exact corpus-wide per-assay mean(w) = 1.0."""
    mz = corpus_mean_z[group_to_assay]  # (G,)
    mw = corpus_mean_w[group_to_assay].clamp_min(1e-8)  # (G,)
    zc = z - mz
    w_raw = torch.exp(LN2 * torch.tanh(zc))
    w_norm = w_raw / mw
    return torch.where(
        non_lowmap.unsqueeze(-1), w_norm, torch.full_like(w_norm, lowmap_val)
    )


class SingleAnnotMWN(nn.Module):
    """Exact Annotation-Input MWN architecture on `n_groups` target groups
    (e.g., 1,929 params for `n_feat=18, n_groups=17, emb_dim=8, hidden=64`).
    Takes ONLY static 128 bp genomic annotations + assay-group embedding (zero Y/loss/h_trunk)."""

    def __init__(self, n_feat: int, n_groups: int, emb_dim: int = 8, hidden: int = 64):
        super().__init__()
        self.assay_emb = nn.Embedding(n_groups, emb_dim)
        self.fc_x = nn.Linear(n_feat, hidden)
        self.fc_e = nn.Linear(emb_dim, hidden, bias=False)
        self.act = nn.SiLU()
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hx = self.fc_x(x).unsqueeze(1)  # (N, 1, H)
        he = self.fc_e(self.assay_emb.weight).unsqueeze(0)  # (1, G, H)
        return self.out(self.act(hx + he)).squeeze(-1)  # (N, G)


_SingleHalfAnnotMWN = SingleAnnotMWN


class AssaySplitAnnotMWN(nn.Module):
    """Assay-Split Annotation-Input MWN (Checker e2257a45 guardrail):
    - `mwn_nonchip` owns ONLY non-ChIP groups (`rna, rna3, cage, dnase, atac`), steered
      exclusively by `v_qmap_clean`.
    - `mwn_chip` owns ONLY ChIP groups (`chip`), steered exclusively by `v_eqtl_clean`.
    Strictly ZERO shared parameters between halves -> changing `s_qmap` has literally 0.0
    effect on ChIP weights, and changing `s_eqtl` has literally 0.0 effect on non-ChIP weights.
    Strictly ZERO Y/loss or h_trunk inputs.
    """

    def __init__(
        self,
        n_feat: int,
        nonchip_group_idx: np.ndarray,
        chip_group_idx: np.ndarray,
        n_groups_total: int = 17,
        emb_dim: int = 8,
        hidden: int = 64,
    ):
        super().__init__()
        nc = np.asarray(nonchip_group_idx, dtype=np.int64)
        ch = np.asarray(chip_group_idx, dtype=np.int64)
        if len(set(nc.tolist()) & set(ch.tolist())) != 0:
            raise ValueError("nonchip_group_idx and chip_group_idx must be disjoint")
        if len(nc) + len(ch) != n_groups_total:
            raise ValueError("nonchip_group_idx + chip_group_idx must partition all groups")
        self.n_groups_total = int(n_groups_total)
        self.register_buffer("nonchip_idx", torch.as_tensor(nc, dtype=torch.long))
        self.register_buffer("chip_idx", torch.as_tensor(ch, dtype=torch.long))
        self.mwn_nonchip = _SingleHalfAnnotMWN(n_feat, len(nc), emb_dim=emb_dim, hidden=hidden)
        self.mwn_chip = _SingleHalfAnnotMWN(n_feat, len(ch), emb_dim=emb_dim, hidden=hidden)

    def forward_nonchip(self, x: torch.Tensor) -> torch.Tensor:
        return self.mwn_nonchip(x)

    def forward_chip(self, x: torch.Tensor) -> torch.Tensor:
        return self.mwn_chip(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_nc = self.mwn_nonchip(x)
        z_ch = self.mwn_chip(x)
        out = torch.empty((x.shape[0], self.n_groups_total), device=x.device, dtype=z_nc.dtype)
        out[:, self.nonchip_idx] = z_nc
        out[:, self.chip_idx] = z_ch
        return out


def fit_assay_split_mwn(
    mwn: AssaySplitAnnotMWN,
    x_feat: torch.Tensor,
    non_lowmap: torch.Tensor,
    s_qmap_17: torch.Tensor,
    s_eqtl_17: torch.Tensor,
    group_to_assay: torch.Tensor,
    group_counts: torch.Tensor,
    lambda_reg: float = 0.20,
    steps: int = 200,
    lr: float = 3e-3,
    lowmap_val: float = 0.10,
) -> dict[str, float]:
    """Fit `mwn_nonchip` strictly on `s_qmap_17[:, nonchip]` and `mwn_chip` strictly on
    `s_eqtl_17[:, chip]`, each RMS-normalized separately over its own groups & non-lowmap bins."""
    nc_idx = mwn.nonchip_idx
    ch_idx = mwn.chip_idx

    # Non-ChIP half (steered ONLY by s_qmap)
    g2a_nc = group_to_assay[nc_idx]
    gc_nc = group_counts[nc_idx]
    g_share_nc = gc_nc.float() / gc_nc.float().sum().clamp_min(1.0)
    w_nc = non_lowmap.float().unsqueeze(1) * g_share_nc.unsqueeze(0)
    den_nc = w_nc.sum().clamp_min(1e-12)
    s_nc = s_qmap_17[:, nc_idx]
    rms_nc = float(torch.sqrt((w_nc * s_nc.pow(2)).sum() / den_nc).item())
    s_nc_norm = s_nc / max(rms_nc, 1e-12)

    # ChIP half (steered ONLY by s_eqtl)
    g2a_ch = group_to_assay[ch_idx]
    gc_ch = group_counts[ch_idx]
    g_share_ch = gc_ch.float() / gc_ch.float().sum().clamp_min(1.0)
    w_ch = non_lowmap.float().unsqueeze(1) * g_share_ch.unsqueeze(0)
    den_ch = w_ch.sum().clamp_min(1e-12)
    s_ch = s_eqtl_17[:, ch_idx]
    rms_ch = float(torch.sqrt((w_ch * s_ch.pow(2)).sum() / den_ch).item())
    s_ch_norm = s_ch / max(rms_ch, 1e-12)

    # Two independent Adam optimizers -> guaranteed zero cross-half state coupling
    opt_nc = torch.optim.Adam(mwn.mwn_nonchip.parameters(), lr=lr)
    opt_ch = torch.optim.Adam(mwn.mwn_chip.parameters(), lr=lr)

    mwn.train()
    loss_nc_val = loss_ch_val = 0.0
    for _ in range(steps):
        # Update non-ChIP half
        z_nc = mwn.forward_nonchip(x_feat)
        w_pred_nc, _ = stabilize_weights(z_nc, non_lowmap, g2a_nc, gc_nc, lowmap_val=lowmap_val)
        align_nc = (w_nc * w_pred_nc * s_nc_norm).sum() / den_nc
        reg_nc = (w_nc * torch.log(w_pred_nc.clamp_min(1e-6)).pow(2)).sum() / den_nc
        loss_nc = -align_nc + lambda_reg * reg_nc
        opt_nc.zero_grad()
        loss_nc.backward()
        opt_nc.step()

        # Update ChIP half
        z_ch = mwn.forward_chip(x_feat)
        w_pred_ch, _ = stabilize_weights(z_ch, non_lowmap, g2a_ch, gc_ch, lowmap_val=lowmap_val)
        align_ch = (w_ch * w_pred_ch * s_ch_norm).sum() / den_ch
        reg_ch = (w_ch * torch.log(w_pred_ch.clamp_min(1e-6)).pow(2)).sum() / den_ch
        loss_ch = -align_ch + lambda_reg * reg_ch
        opt_ch.zero_grad()
        loss_ch.backward()
        opt_ch.step()

        loss_nc_val = float(loss_nc.detach().item())
        loss_ch_val = float(loss_ch.detach().item())

    mwn.eval()
    return {
        "rms_s_qmap_nonchip": rms_nc,
        "rms_s_eqtl_chip": rms_ch,
        "loss_mwn_nonchip": loss_nc_val,
        "loss_mwn_chip": loss_ch_val,
    }


def fit_single_mwn(
    mwn: SingleAnnotMWN,
    x_feat: torch.Tensor,
    non_lowmap: torch.Tensor,
    s_target_17: torch.Tensor,
    group_to_assay: torch.Tensor,
    group_counts: torch.Tensor,
    lambda_reg: float = 0.20,
    steps: int = 200,
    lr: float = 3e-3,
    lowmap_val: float = 0.10,
) -> dict[str, float]:
    """Fit a single `SingleAnnotMWN` across ALL target groups steered by a single target
    score `s_target_17` (e.g., pure eQTL all-distance steering across all 17 groups), with
    track-count-weighted global RMS normalization and exact per-assay mean(w) = 1.0."""
    g_share = group_counts.float() / group_counts.float().sum().clamp_min(1.0)
    w_cell = non_lowmap.float().unsqueeze(1) * g_share.unsqueeze(0)
    den = w_cell.sum().clamp_min(1e-12)
    rms_s = float(torch.sqrt((w_cell * s_target_17.pow(2)).sum() / den).item())
    s_norm = s_target_17 / max(rms_s, 1e-12)

    opt = torch.optim.Adam(mwn.parameters(), lr=lr)
    mwn.train()
    loss_val = 0.0
    for _ in range(steps):
        z = mwn(x_feat)
        w_pred, _ = stabilize_weights(
            z, non_lowmap, group_to_assay, group_counts, lowmap_val=lowmap_val
        )
        align = (w_cell * w_pred * s_norm).sum() / den
        reg = (w_cell * torch.log(w_pred.clamp_min(1e-6)).pow(2)).sum() / den
        loss = -align + lambda_reg * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_val = float(loss.detach().item())

    mwn.eval()
    return {
        "rms_s_eqtl_all17": rms_s,
        "loss_mwn_all17": loss_val,
    }


# -- eQTL & Qmap steering helpers (self-contained inside baskerville) --------------


def untransform_diff(preds: torch.Tensor, targets_df: pd.DataFrame) -> torch.Tensor:
    """Autograd-safe untransform matching Stage 3A & lab eQTL scorer (unclip=True, unscale=False)."""
    device, dtype = preds.device, preds.dtype
    y = preds
    if "clip_soft" in targets_df.columns:
        cs = torch.as_tensor(
            targets_df["clip_soft"].to_numpy(dtype=np.float32), device=device, dtype=dtype
        ).unsqueeze(1)
        y = torch.where(y > cs, cs - 1.0 + (y - cs + 1.0) ** 2, y)
    ss_vals = targets_df["sum_stat"].astype(str).to_numpy()
    sqrt_mask = torch.as_tensor(
        np.array(["_sqrt" in s for s in ss_vals], dtype=bool), device=device
    ).unsqueeze(1)
    if sqrt_mask.any():
        y = torch.where(sqrt_mask, -1.0 + (y + 1.0) ** 2, y)
    exp75_mask = torch.as_tensor(
        np.array(["_exp75" in s for s in ss_vals], dtype=bool), device=device
    ).unsqueeze(1)
    if exp75_mask.any():
        y = torch.where(
            exp75_mask, -1.0 + torch.clamp(y + 1.0, min=0.0) ** (4.0 / 3.0), y
        )
    return y


def default_gtex_tissue_tracks(targets_df: pd.DataFrame) -> dict[str, list[int]]:
    d = targets_df["description"].astype(str)
    out: dict[str, list[int]] = {}
    for i, desc in enumerate(d):
        if desc.startswith("RNA:") and targets_df.iloc[i].get("group", "") == "gtex":
            out.setdefault(desc[4:], []).append(i)
    return out


def tissue_key(t: str) -> str:
    k = t.lower().replace("-", "_")
    return {
        "cells_ebv_transformed_lymphocytes": "cells_lcl_ebv_transformed_lymphocytes"
    }.get(k, k)


def load_gene_exons(genes_bed: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    df = pd.read_csv(
        genes_bed,
        sep="\t",
        header=None,
        usecols=[0, 1, 2, 3],
        names=["chrom", "start", "end", "name"],
        dtype={"chrom": str, "name": str},
    )
    df["gid"] = df["name"].str.split(".").str[0]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for gid, grp in df.groupby("gid", sort=False):
        out[str(gid)] = (
            grp["start"].to_numpy(np.int64),
            grp["end"].to_numpy(np.int64),
        )
    return out


def compute_sparse_adjoint_and_val(
    y_cov: torch.Tensor,
    ti_np: np.ndarray,
    bi_np: np.ndarray,
    w_np: np.ndarray,
    targets_df: pd.DataFrame,
) -> tuple[float, torch.Tensor]:
    device = y_cov.device
    ti_t = torch.as_tensor(ti_np, device=device, dtype=torch.long)
    bi_t = torch.as_tensor(bi_np, device=device, dtype=torch.long)
    w_t = torch.as_tensor(w_np, device=device, dtype=torch.float32)
    sub = y_cov.index_select(0, ti_t).index_select(1, bi_t).detach().clone().requires_grad_(True)
    with torch.enable_grad():
        u = untransform_diff(sub, targets_df.iloc[ti_np])
        s = torch.clamp(u.sum(dim=1), min=0.0)
        val = (torch.log2(s + 1.0) * w_t).sum()
        (g_sub,) = torch.autograd.grad(val, sub)
    return float(val.detach().cpu().item()), g_sub.detach()


def build_genevar_32bp_masks(
    win_df: pd.DataFrame, bin8_bed: str | Path, target_len: int, pool_width: int
) -> np.ndarray:
    need_c = set(win_df["chrom"].unique())
    gv_by_chr: dict[str, tuple[list[int], list[int]]] = {c: ([], []) for c in need_c}
    opener = gzip.open if str(bin8_bed).endswith(".gz") else open
    with opener(bin8_bed, "rt") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and parts[3] == "gene_var" and parts[0] in gv_by_chr:
                gv_by_chr[parts[0]][0].append(int(parts[1]))
                gv_by_chr[parts[0]][1].append(int(parts[2]))

    masks = np.zeros((len(win_df), target_len), dtype=np.float32)
    for c, grp in win_df.groupby("chrom", sort=False):
        s_a = np.asarray(gv_by_chr[c][0], dtype=np.int64)
        e_a = np.asarray(gv_by_chr[c][1], dtype=np.int64)
        if len(s_a) == 0:
            continue
        o = np.argsort(s_a)
        s_a, e_a = s_a[o], e_a[o]
        for idx_row, ws, we in zip(
            grp.index, grp["start"].to_numpy(np.int64), grp["end"].to_numpy(np.int64)
        ):
            i0 = int(np.searchsorted(e_a, ws, side="right"))
            i1 = int(np.searchsorted(s_a, we, side="left"))
            if i0 >= i1:
                continue
            row = masks[idx_row]
            for s, e in zip(s_a[i0:i1], e_a[i0:i1]):
                b0 = max(0, (int(s) - int(ws)) // pool_width)
                b1 = min(target_len, -(-(int(e) - int(ws)) // pool_width))
                if b1 > b0:
                    row[b0:b1] = 1.0
    return masks


def qmap_masked_proj_loss(
    qmap: metrics.QmapCrossTrackLoss,
    zp: torch.Tensor,
    zy: torch.Tensor,
    bin_mask: torch.Tensor,
    self_mode: bool = False,
) -> torch.Tensor:
    """QmapCrossTrackLoss(form='proj') restricted to bin_mask (B, L) on kept RNA groups."""
    w = qmap.position_weights.view(1, 1, -1) * bin_mask.unsqueeze(0)
    n_eff = w.sum().clamp_min(1.0)
    a = zp - qmap._group_mean(zp)
    if self_mode:
        aa = (w * a.pow(2)).sum((1, 2)).clamp_min(1e-20)
        per_t = -aa.sqrt() / n_eff.sqrt()
        return (qmap.track_weight * per_t).sum()
    b = zy - qmap._group_mean(zy)
    bb = (w * b.pow(2)).sum((1, 2))
    aa = (w * a.pow(2)).sum((1, 2)).clamp_min((0.01 * bb).clamp_min(1e-20))
    ab = (w * a * b).sum((1, 2))
    per_t = (bb.sqrt() - ab / aa.sqrt()) / n_eff.sqrt()
    return (qmap.track_weight * per_t).sum()


def compute_eqtl_batched_grads(
    model_cov_fn,
    trunk_params: list[torch.Tensor],
    pair_items: list[dict],
    targets_df: pd.DataFrame,
    sp_np: np.ndarray,
    device: torch.device,
    margin: float = 0.01,
    fwd_batch_pairs: int = 4,
    bwd_batch_pairs: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Exact mathematically lossless batched computation of `(v_eqtl, v_eqtl_self)` for
    symmetric L_margin (`|s_hat| < margin`, single-strand deterministic orientation).

    Uses linearity of differentiation by partitioning active pairs into:
      - `agree` (`sgn_real == sgn_self`): contributes identically to `v_eqtl` and `v_self`
      - `disagree` (`sgn_real == -sgn_self`): contributes with opposite signs
    So `v_eqtl = (G_agree + G_disagree) / N_total` and `v_self = (G_agree - G_disagree) / N_total`,
    requiring ZERO backward passes on inactive pairs and ONLY ONE backward pass per batch
    of `bwd_batch_pairs` active pairs!
    """
    n_trunk = sum(p.numel() for p in trunk_params)
    sp_t = torch.as_tensor(sp_np, device=device, dtype=torch.long)
    target_len = int(pair_items[0]["target_len"]) if pair_items else 16384

    # Stage 1: fast no_grad batched forward to compute s_hat & sparse adjoints
    agree_items: list[dict] = []
    disagree_items: list[dict] = []
    n_scored = 0

    for i0 in range(0, len(pair_items), fwd_batch_pairs):
        chunk = pair_items[i0:i0 + fwd_batch_pairs]
        seq_list = []
        for it in chunk:
            x1, x2 = it["x_ref"], it["x_alt"]
            if it["use_rc"]:
                seq_list.append(dna.torch_rc(x1[None])[0])
                seq_list.append(dna.torch_rc(x2[None])[0])
            else:
                seq_list.append(x1)
                seq_list.append(x2)
        xb = torch.stack(seq_list, dim=0).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            cov = model_cov_fn(xb).float()
        for k, it in enumerate(chunk):
            c1, c2 = cov[2 * k], cov[2 * k + 1]
            if it["use_rc"]:
                y1 = torch.flip(c1, [1])[sp_t, :]
                y2 = torch.flip(c2, [1])[sp_t, :]
            else:
                y1, y2 = c1, c2
            v1, g1 = compute_sparse_adjoint_and_val(
                y1, it["ti_np"], it["bi_np"], it["w_np"], targets_df
            )
            v2, g2 = compute_sparse_adjoint_and_val(
                y2, it["ti_np"], it["bi_np"], it["w_np"], targets_df
            )
            s_hat = v2 - v1
            n_scored += 1
            if abs(s_hat) < margin:
                sgn_real = 1.0 if it["afc_mean"] > 0.0 else -1.0
                sgn_self = 1.0 if s_hat >= 0.0 else -1.0
                rec = {
                    "x_ref": it["x_ref"],
                    "x_alt": it["x_alt"],
                    "use_rc": it["use_rc"],
                    "ti_np": it["ti_np"],
                    "bi_np": it["bi_np"],
                    "g1": g1.cpu(),
                    "g2": g2.cpu(),
                    "sgn_real": sgn_real,
                }
                if sgn_real == sgn_self:
                    agree_items.append(rec)
                else:
                    disagree_items.append(rec)
        del xb, cov

    # Stage 2: 1 batched forward+backward per bwd_batch_pairs active pairs
    def _accum_group(items: list[dict]) -> torch.Tensor:
        acc = torch.zeros(n_trunk, device=device, dtype=torch.float64)
        for i0 in range(0, len(items), bwd_batch_pairs):
            chunk = items[i0:i0 + bwd_batch_pairs]
            seq_list = []
            for it in chunk:
                x1, x2 = it["x_ref"], it["x_alt"]
                if it["use_rc"]:
                    seq_list.append(dna.torch_rc(x1[None])[0])
                    seq_list.append(dna.torch_rc(x2[None])[0])
                else:
                    seq_list.append(x1)
                    seq_list.append(x2)
            xb = torch.stack(seq_list, dim=0).to(device=device, dtype=torch.float32)
            cov = model_cov_fn(xb).float()
            loss_b = torch.zeros((), device=device, dtype=torch.float32)
            for k, it in enumerate(chunk):
                g1 = it["g1"].to(device=device, dtype=torch.float32)
                g2 = it["g2"].to(device=device, dtype=torch.float32)
                bi_t = torch.as_tensor(it["bi_np"], device=device, dtype=torch.long)
                if it["use_rc"]:
                    ti_t = torch.as_tensor(sp_np[it["ti_np"]], device=device, dtype=torch.long)
                    bi_use = (target_len - 1) - bi_t
                else:
                    ti_t = torch.as_tensor(it["ti_np"], device=device, dtype=torch.long)
                    bi_use = bi_t
                diff_k = (
                    (cov[2 * k + 1].index_select(0, ti_t).index_select(1, bi_use) * g2).sum()
                    - (cov[2 * k].index_select(0, ti_t).index_select(1, bi_use) * g1).sum()
                )
                loss_b = loss_b + (-float(it["sgn_real"])) * diff_k
            gs = torch.autograd.grad(loss_b, trunk_params, allow_unused=True)
            gv = torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).double().reshape(-1)
                    for g, p in zip(gs, trunk_params)
                ]
            )
            acc.add_(gv)
            del xb, cov, loss_b, gs, gv
        return acc

    g_agree = _accum_group(agree_items)
    g_disagree = _accum_group(disagree_items)
    denom = float(max(n_scored, 1))
    v_eqtl = ((g_agree + g_disagree) / denom).float()
    v_self = ((g_agree - g_disagree) / denom).float()
    n_active = len(agree_items) + len(disagree_items)
    return v_eqtl, v_self, n_active, n_scored


# -- Config & Main Online Controller ----------------------------------------------


@dataclasses.dataclass
class DualMWNConfig:
    cache_dir: str
    eqtl_pairs_tsv: str
    genes_bed: str
    qmap_windows_tsv: str | None = None
    bin8_bed: str | None = None
    mode: str = "dual_split"  # "dual_split" (Stage 3B) | "eqtl_all17" (Round 11 pure eQTL all 17g)
    dataset: int = 0
    start_epoch: int = 4
    refresh_every: int = 1
    end_epoch: int | None = None
    lambda_reg: float = 0.20
    lowmap_weight: float = 0.10
    n_u_windows: int = 64
    n_qmap_windows: int = 256
    n_eqtl_pairs: int = 1024
    n_fd_windows: int = 64
    eqtl_margin: float = 0.01
    eqtl_ema_beta: float = 0.70
    fd_eps_rel: float = 1e-6
    max_fd_rel_err: float = 0.05
    mwn_steps: int = 200
    mwn_lr: float = 3e-3
    mwn_emb_dim: int = 8
    mwn_hidden: int = 64
    qmap_batch_size: int = 4
    fd_batch_size: int = 4
    eqtl_fwd_pairs: int = 4
    eqtl_bwd_pairs: int = 2
    rna_groups: tuple = ("encode-rna", "gtex", "smart")
    seed: int = 20261224
    probe_windows: int = 500
    enforce_ieee_triton: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "DualMWNConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"dual_mwn_steering: unknown keys {unknown}")
        cfg = cls(**d)
        cfg.rna_groups = tuple(cfg.rna_groups)
        if cfg.mode not in ("dual_split", "eqtl_all17"):
            raise ValueError(
                f"dual_mwn_steering: unknown mode {cfg.mode!r} (expected 'dual_split' or 'eqtl_all17')"
            )
        if cfg.refresh_every < 1:
            raise ValueError("dual_mwn_steering: refresh_every must be >= 1")
        if cfg.end_epoch is not None and cfg.end_epoch < cfg.start_epoch:
            raise ValueError("dual_mwn_steering: end_epoch must be >= start_epoch")
        if cfg.mode == "dual_split":
            if not cfg.qmap_windows_tsv or not cfg.bin8_bed:
                raise ValueError("dual_mwn_steering (dual_split): qmap_windows_tsv and bin8_bed are required")
        else:
            if cfg.qmap_windows_tsv:
                raise ValueError(
                    "LEAKAGE: dual_mwn_steering (eqtl_all17) must not set qmap_windows_tsv (zero fold1 usage!)"
                )
        if not (0.0 <= cfg.eqtl_ema_beta < 1.0):
            raise ValueError("dual_mwn_steering: eqtl_ema_beta must be in [0, 1)")
        if cfg.lambda_reg < 0.0:
            raise ValueError("dual_mwn_steering: lambda_reg must be >= 0")
        return cfg


class DualMWNSteering:
    """Online Annotation-Input Meta-Weight-Net controller.

    Supports two modes:
      - `dual_split` (Stage 3B): Assay-split dual steering (`fold1` val_genevar_qmap -> non-ChIP;
        `folds 2..9` eQTL -> ChIP).
      - `eqtl_all17` (Round 11 Proposal 1): Pure `folds 2..9` all-distance `PIP >= 0.9` eQTL
        steering across ALL 17 target groups via a single `SingleAnnotMWN` (1,929 params), with
        ZERO `fold0` and ZERO `fold1` usage, configurable refresh cadence (`refresh_every`), and
        exact mid-training freeze after `end_epoch`.
    """

    def __init__(
        self,
        config: dict,
        train_ds: dataset.SeqDataset,
        steer_ds: dataset.SeqDataset | None,
        loss_params: dict,
        device: torch.device,
        out_dir: str | None = None,
    ):
        self.cfg = DualMWNConfig.from_dict(config)
        self.di = int(self.cfg.dataset)
        self.device = device
        self.out_dir = out_dir
        self.loss_params = loss_params

        if loss_params.get("loss", "").lower() != "poisson_tree":
            raise ValueError("dual_mwn_steering requires poisson_tree loss")

        # 1. Strict leakage hygiene on train_ds (folds 2..9 ONLY) and steer_ds
        if self.cfg.mode == "dual_split":
            if steer_ds is None:
                raise ValueError("dual_mwn_steering (dual_split) requires steer_ds (fold1)")
            RS.check_valid_fold(steer_ds)
            self.steer_ds = steer_ds
        else:
            if steer_ds is not None:
                raise ValueError(
                    "LEAKAGE: dual_mwn_steering (eqtl_all17) must receive steer_ds=None (zero fold1 usage!)"
                )
            self.steer_ds = None
        for zf in train_ds.zarr_files:
            bn = os.path.basename(zf.rstrip("/"))
            if bn in ("fold0.zarr", "fold1.zarr"):
                raise ValueError(f"LEAKAGE: {bn} found in train_ds!")
        # Eval-mode view of train_ds (no stochastic augmentation) for u_cov, v_eqtl, FD Jv
        self.train_eval_ds = dataset.SeqDataset(
            train_ds.data_dir,
            split_label="train",
            mode="eval",
            extra_crop_bp=train_ds.extra_crop_bp,
            extra_crop_bins=train_ds.extra_crop_bins,
            skip_genes=True,
            fold=train_ds.fold,
            cross=train_ds.cross,
        )
        for zf in self.train_eval_ds.zarr_files:
            bn = os.path.basename(zf.rstrip("/"))
            if bn in ("fold0.zarr", "fold1.zarr"):
                raise ValueError(f"LEAKAGE: {bn} found in train_eval_ds!")

        self.targets_df = train_ds.targets_df.copy()
        self.strand_pair = np.asarray(train_ds.strand_pair, dtype=np.int64)
        self.target_length = int(train_ds.target_length)
        self.pool_width = int(train_ds.pool_width)
        assert self.target_length % BIN128 == 0

        # 2. Build 17-group <-> 6-assay <-> 768-track mappings & assert strand-pair symmetry
        groups = self.targets_df["group"].astype(str).to_numpy()
        self.group_names = sorted(set(groups.tolist()))
        g2i = {g: i for i, g in enumerate(self.group_names)}
        self.track_group_ids = np.array([g2i[g] for g in groups], dtype=np.int64)
        if not np.array_equal(self.track_group_ids, self.track_group_ids[self.strand_pair]):
            raise ValueError("Strand-paired tracks belong to different targets.txt groups!")
        self.group_counts = np.bincount(self.track_group_ids, minlength=len(self.group_names)).astype(np.int64)

        g2a = self.targets_df.groupby("group")["assay"].first().to_dict()
        a2i = {a: i for i, a in enumerate(ASSAY_NAMES)}
        self.group_to_assay = np.array([a2i[g2a[g]] for g in self.group_names], dtype=np.int64)

        chip_assay_i = a2i["chip"]
        self.chip_group_idx = np.flatnonzero(self.group_to_assay == chip_assay_i)
        self.nonchip_group_idx = np.flatnonzero(self.group_to_assay != chip_assay_i)
        assert len(self.chip_group_idx) > 0 and len(self.nonchip_group_idx) > 0

        self.track_group_ids_t = torch.as_tensor(self.track_group_ids, device=device, dtype=torch.long)
        self.group_to_assay_t = torch.as_tensor(self.group_to_assay, device=device, dtype=torch.long)
        self.group_counts_t = torch.as_tensor(self.group_counts, device=device, dtype=torch.float32)

        gmat = np.zeros((len(self.group_names), len(groups)), dtype=np.float32)
        for ti, gi in enumerate(self.track_group_ids):
            gmat[gi, ti] = 1.0 / float(self.group_counts[gi])
        self.group_mean_mat_t = torch.from_numpy(gmat).to(device)

        # 3. Load static 128 bp annotation cache (strictly folds 2..9)
        cdir = Path(self.cfg.cache_dir)
        meta = np.load(cdir / "metadata.npz", allow_pickle=True)
        self.cache_seq_indexes = meta["seq_indexes"].astype(np.int64)
        self.seq_index_to_cache_row = meta["seq_index_to_cache_row"].astype(np.int32)
        cache_splits = meta["split"].astype(str)
        if np.any(cache_splits == "fold0") or np.any(cache_splits == "fold1"):
            raise ValueError("LEAKAGE: fold0 or fold1 found in annotation cache!")
        # Verify exact coordinate parity against train_ds.seqs_bed
        bed_tr = train_ds.seqs_bed.iloc[train_ds.seq_indexes].reset_index(drop=True)
        assert len(bed_tr) == len(self.cache_seq_indexes), "Cache window count mismatch vs train_ds!"
        assert np.array_equal(train_ds.seq_indexes, self.cache_seq_indexes), "Cache seq_indexes mismatch!"
        assert (bed_tr["chrom"].to_numpy() == meta["chrom"].astype(str)).all(), "Cache chrom mismatch!"
        assert (bed_tr["start"].to_numpy() == meta["start"].astype(np.int64)).all(), "Cache start mismatch!"
        f01_rows = np.flatnonzero(train_ds.seqs_bed["label"].isin(["fold0", "fold1"]).to_numpy())
        assert (self.seq_index_to_cache_row[f01_rows] == -1).all(), "LEAKAGE: fold0/fold1 mapped in cache!"

        # Load cache arrays into CPU RAM (~2.5 GB total) for fast zero-IPC indexing
        self.features_z_fp16 = torch.from_numpy(np.load(cdir / "features_z_fp16.npy"))  # (N_win, 4096, 18) fp16
        self.lowmap_mask = torch.from_numpy(np.load(cdir / "lowmap_mask.npy"))  # (N_win, 4096) bool
        self.bin8_ids = np.load(cdir / "bin8_ccre4_ids.npy")  # (N_win, 4096) uint8
        self.n_feat = int(self.features_z_fp16.shape[-1])
        self.n_cache_win = int(self.features_z_fp16.shape[0])

        # 4. Initialize Annotation-Input MWN + corpus normalization buffers
        if self.cfg.mode == "dual_split":
            self.mwn = AssaySplitAnnotMWN(
                n_feat=self.n_feat,
                nonchip_group_idx=self.nonchip_group_idx,
                chip_group_idx=self.chip_group_idx,
                n_groups_total=len(self.group_names),
                emb_dim=self.cfg.mwn_emb_dim,
                hidden=self.cfg.mwn_hidden,
            ).to(device)
        else:
            self.mwn = SingleAnnotMWN(
                n_feat=self.n_feat,
                n_groups=len(self.group_names),
                emb_dim=self.cfg.mwn_emb_dim,
                hidden=self.cfg.mwn_hidden,
            ).to(device)
        self.mwn.eval()
        self.corpus_mean_z = torch.zeros(len(ASSAY_NAMES), device=device, dtype=torch.float32)
        self.corpus_mean_w = torch.ones(len(ASSAY_NAMES), device=device, dtype=torch.float32)

        # 5. Setup fold1 val_genevar_qmap windows & loss module (ONLY in dual_split mode!)
        if self.cfg.mode == "dual_split":
            qdf = pd.read_csv(self.cfg.qmap_windows_tsv, sep="\t")
            if (qdf["split"] == "fold0").any():
                raise ValueError("LEAKAGE: fold0 in qmap_windows_tsv!")
            qdf_v = qdf[qdf["partition"] == "V"].reset_index(drop=True)
            if not (qdf_v["split"] == "fold1").all():
                raise ValueError("qmap partition V must be strictly fold1!")
            rng_q = np.random.default_rng(self.cfg.seed + 11)
            n_q = min(self.cfg.n_qmap_windows, len(qdf_v))
            sel_q = np.sort(rng_q.choice(len(qdf_v), size=n_q, replace=False))
            self.qmap_df = qdf_v.iloc[sel_q].reset_index(drop=True)
            # Verify exact coordinate parity against steer_ds (fold1)
            steer_bed = steer_ds.seqs_bed.iloc[steer_ds.seq_indexes].reset_index(drop=True)
            v_idx = self.qmap_df["valid_ds_idx"].to_numpy(np.int64)
            assert (steer_bed.iloc[v_idx]["chrom"].to_numpy() == self.qmap_df["chrom"].to_numpy()).all()
            assert (steer_bed.iloc[v_idx]["start"].to_numpy() == self.qmap_df["start"].to_numpy()).all()
            self.qmap_gv_masks = build_genevar_32bp_masks(
                self.qmap_df, self.cfg.bin8_bed, self.target_length, self.pool_width
            )

            self.qmap_loss = metrics.QmapCrossTrackLoss(
                self.targets_df,
                train_ds.target_hist,
                weight_range=loss_params.get("weight_range", 10),
                weight_exp=loss_params.get("weight_exp", 8),
                form="proj",
            ).to(device)
            self.qmap_loss = RS.restrict_qmap(self.qmap_loss, self.cfg.rna_groups)
            self.qmap_loss.register_buffer(
                "position_weights",
                metrics.position_weights(
                    self.target_length,
                    self.qmap_loss.weight_range,
                    self.qmap_loss.weight_exp,
                    device,
                ),
            )
        else:
            self.qmap_df = None
            self.qmap_gv_masks = None
            self.qmap_loss = None
        self.tree_loss_val = PB.restricted_tree_loss(loss_params).to(device)
        self.tree_loss_fd = RS.trainer_parse_loss(loss_params)
        self.tree_loss_fd.reduction = "none"
        self.tree_loss_fd = self.tree_loss_fd.to(device)

        # 6. Setup folds 2..9 PIP>=0.9 Pool 3 eQTL pairs (strictly zero fold0 & zero fold1!)
        edf = pd.read_csv(self.cfg.eqtl_pairs_tsv, sep="\t", dtype={"gene": str})
        if (edf["split"] == "fold0").any():
            raise ValueError("LEAKAGE: fold0 found in eqtl_pairs_tsv!")
        edf_tr = edf[edf["partition"].isin(["A", "B"])].reset_index(drop=True)
        if (edf_tr["split"] == "fold0").any() or (edf_tr["split"] == "fold1").any():
            raise ValueError("LEAKAGE: fold0 or fold1 found in training eQTL pool!")
        if "in_pool3_alldist_all" in edf_tr.columns:
            edf_tr = edf_tr[edf_tr["in_pool3_alldist_all"].astype(bool)].reset_index(drop=True)

        # Map each eQTL pair's (split, window) -> exact train_eval_ds index
        fold_offsets = {}
        for zi, zf in enumerate(self.train_eval_ds.zarr_files):
            fname = os.path.basename(zf.rstrip("/")).removesuffix(".zarr")
            fold_offsets[fname] = int(self.train_eval_ds.zarr_cumseqs[zi])
        edf_tr["train_ds_idx"] = [
            fold_offsets[sp] + int(wi) for sp, wi in zip(edf_tr["split"], edf_tr["window"])
        ]
        # Verify exact coordinate containment for every eQTL pair
        tr_bed_all = self.train_eval_ds.seqs_bed.iloc[self.train_eval_ds.seq_indexes].reset_index(drop=True)
        tidx = edf_tr["train_ds_idx"].to_numpy(np.int64)
        assert (tr_bed_all.iloc[tidx]["chrom"].to_numpy() == edf_tr["chrom"].to_numpy()).all()
        assert (
            (edf_tr["pos"].to_numpy(np.int64) - 1 >= tr_bed_all.iloc[tidx]["start"].to_numpy(np.int64))
            & (edf_tr["pos"].to_numpy(np.int64) - 1 < tr_bed_all.iloc[tidx]["end"].to_numpy(np.int64))
        ).all(), "eQTL pos outside mapped train_eval_ds window!"

        self.eqtl_df = edf_tr
        self.gene_exons = load_gene_exons(self.cfg.genes_bed)
        self.gtex_tracks = default_gtex_tissue_tracks(self.targets_df)

        # Deterministic without-replacement sampling permutations
        self._eqtl_perm = np.random.default_rng(self.cfg.seed + 22).permutation(len(self.eqtl_df))
        self._eqtl_cursor = 0
        self._win_perm = np.random.default_rng(self.cfg.seed + 33).permutation(self.n_cache_win)
        self._win_cursor = 0

        # Fixed probe windows for smooth epoch-to-epoch r(w_ep, w_ep-1) tracking
        rng_p = np.random.default_rng(self.cfg.seed + 44)
        n_probe = min(self.cfg.probe_windows, self.n_cache_win)
        self._probe_rows = np.sort(rng_p.choice(self.n_cache_win, size=n_probe, replace=False))

        # Persistent dynamic state (saved in last.ckpt)
        self.last_refresh_epoch = -1
        self.v_qmap_prev: torch.Tensor | None = None
        self.v_eqtl_ema: torch.Tensor | None = None
        self.v_eqtl_prev: torch.Tensor | None = None
        self.w_probe_prev: np.ndarray | None = None

        n_mwn_params = sum(p.numel() for p in self.mwn.parameters())
        q_info = f"qmap_V={len(self.qmap_df)} (fold1)" if self.qmap_df is not None else "qmap=OFF (0% fold1)"
        print(
            f"[DualMWNSteering mode={self.cfg.mode}] Ready: cache={self.n_cache_win} wins (F={self.n_feat}), "
            f"mwn_params={n_mwn_params}, groups={len(self.group_names)} "
            f"(nonchip={len(self.nonchip_group_idx)}g, chip={len(self.chip_group_idx)}g), "
            f"{q_info}, eqtl_pool={len(self.eqtl_df)} (folds 2..9), "
            f"schedule=ep {self.cfg.start_epoch}..{self.cfg.end_epoch} every {self.cfg.refresh_every}, "
            f"n_fd={self.cfg.n_fd_windows}, lambda_reg={self.cfg.lambda_reg}",
            flush=True,
        )

    # -- Inner-loop interface ------------------------------------------------------

    def active_for(self, di: int, epoch: int) -> bool:
        return di == self.di and epoch >= self.cfg.start_epoch

    def due(self, epoch: int) -> bool:
        if epoch < self.cfg.start_epoch:
            return False
        if self.cfg.end_epoch is not None and epoch > self.cfg.end_epoch:
            return False
        if (epoch - self.cfg.start_epoch) % self.cfg.refresh_every != 0:
            return False
        return epoch > self.last_refresh_epoch

    @torch.no_grad()
    def batch_weights(self, bd: BatchData, device: torch.device) -> torch.Tensor:
        """Compute exact `(B, T, L)` float32 bin weights for an inner-loop training batch.
        Applies exact RC flip matching `SeqDataset.__getitem__` before `4x` 128bp->32bp expansion."""
        if self.last_refresh_epoch < self.cfg.start_epoch:
            raise RuntimeError(
                f"DualMWNSteering.batch_weights called before first refresh "
                f"(last_refresh_epoch={self.last_refresh_epoch} < start_epoch={self.cfg.start_epoch})!"
            )
        if bd.seq_index is None:
            raise RuntimeError("DualMWNSteering requires BatchData.seq_index!")
        seq_idx_np = bd.seq_index.detach().cpu().numpy().astype(np.int64)
        cache_rows = self.seq_index_to_cache_row[seq_idx_np]
        if (cache_rows < 0).any():
            raise RuntimeError(
                f"LEAKAGE: non-training seq_index {seq_idx_np[cache_rows < 0].tolist()} in batch_weights!"
            )

        rows_t = torch.as_tensor(cache_rows, dtype=torch.long)
        x_feat = self.features_z_fp16[rows_t].to(device=device, dtype=torch.float32, non_blocking=True)  # (B, 4096, 18)
        lm = self.lowmap_mask[rows_t].to(device=device, non_blocking=True)  # (B, 4096) bool

        # Exact RC alignment with SeqDataset.__getitem__
        if bd.rc is not None:
            rc_mask = bd.rc.to(device=device, dtype=torch.bool)
            if rc_mask.any():
                x_feat = torch.where(
                    rc_mask[:, None, None], torch.flip(x_feat, [1]), x_feat
                )
                lm = torch.where(rc_mask[:, None], torch.flip(lm, [1]), lm)

        B, L128, F = x_feat.shape
        z = self.mwn(x_feat.reshape(B * L128, F)).reshape(B, L128, -1)  # (B, 4096, 17)
        w17 = apply_corpus_stabilization(
            z,
            ~lm,
            self.group_to_assay_t,
            self.corpus_mean_z,
            self.corpus_mean_w,
            lowmap_val=self.cfg.lowmap_weight,
        )  # (B, 4096, 17)
        # Broadcast 17 groups -> 768 tracks & transpose to (B, 768, 4096), then 4x -> (B, 768, 16384)
        w_tracks_128 = w17.index_select(2, self.track_group_ids_t).permute(0, 2, 1).contiguous()
        return w_tracks_128.repeat_interleave(BIN128, dim=-1)

    # -- Sampling helpers ----------------------------------------------------------

    def _next_train_windows(self, n: int) -> np.ndarray:
        out = []
        while len(out) < n:
            take = min(n - len(out), len(self._win_perm) - self._win_cursor)
            out.extend(self._win_perm[self._win_cursor:self._win_cursor + take].tolist())
            self._win_cursor += take
            if self._win_cursor >= len(self._win_perm):
                self._win_perm = np.random.default_rng(self.cfg.seed + 1000 + self.last_refresh_epoch).permutation(
                    self.n_cache_win
                )
                self._win_cursor = 0
        return np.asarray(out, dtype=np.int64)

    def _next_eqtl_rows(self, n: int) -> pd.DataFrame:
        out = []
        while len(out) < n:
            take = min(n - len(out), len(self._eqtl_perm) - self._eqtl_cursor)
            out.extend(self._eqtl_perm[self._eqtl_cursor:self._eqtl_cursor + take].tolist())
            self._eqtl_cursor += take
            if self._eqtl_cursor >= len(self._eqtl_perm):
                self._eqtl_perm = np.random.default_rng(self.cfg.seed + 2000 + self.last_refresh_epoch).permutation(
                    len(self.eqtl_df)
                )
                self._eqtl_cursor = 0
        return self.eqtl_df.iloc[out].sort_values(["train_ds_idx", "pos"]).reset_index(drop=True)

    # -- Outer-loop refresh --------------------------------------------------------

    def refresh(self, module, epoch: int) -> dict[str, float]:
        """Run one complete outer-loop dual refresh at the Schedule-Free eval point."""
        t_all = time.time()
        device = self.device
        model = module.model
        raw_opt = module._raw_optimizer()

        # Schedule-Free AdamW hygiene: strictly opt.eval() + model.eval()
        if module.schedule == "free":
            raw_opt.eval()
        model.eval()
        for m in model.modules():
            if m.training:
                raise RuntimeError("DualMWNSteering.refresh: model not in eval() mode!")

        trunk_params = RS.trunk_parameters(model)
        fp = PB.FlatParams(trunk_params)
        theta0 = fp.flat()
        buffers = {k: v.detach().clone() for k, v in model.named_buffers()}

        # Save PyTorch TF32 settings to restore cleanly afterward
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_fp32_prec = torch.get_float32_matmul_precision()

        eff_di = module.model_di
        mf = lambda x: model(x, self.di, di=eff_di).coverage  # noqa: E731
        devices_rng = [device] if device.type == "cuda" else []

        try:
            with torch.random.fork_rng(devices=devices_rng):
                # --- (A) Compute u_cov on 64 sampled folds 2..9 windows ---
                t0 = time.time()
                if device.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    torch.set_float32_matmul_precision("high")
                u_wins = self._next_train_windows(self.cfg.n_u_windows)
                u_acc = torch.zeros(len(theta0), device=device, dtype=torch.float64)
                n_u = 0
                for bi in range(0, len(u_wins), self.cfg.qmap_batch_size):
                    idx_b = u_wins[bi:bi + self.cfg.qmap_batch_size]
                    bd = BatchData.collate([self.train_eval_ds[int(j)] for j in idx_b])
                    x = bd.sequence.to(device=device, dtype=torch.float32)
                    y = bd.coverage_targets.to(device=device, dtype=torch.float32)
                    with torch.autocast(device_type=device.type, enabled=False):
                        cov = mf(x).float()
                        loss_u = self.tree_loss_val(cov, y).mean()
                    gs = torch.autograd.grad(loss_u, trunk_params, allow_unused=True)
                    gv = torch.cat(
                        [(torch.zeros_like(p) if g is None else g).double().reshape(-1) for g, p in zip(gs, trunk_params)]
                    )
                    u_acc.add_(gv, alpha=float(len(idx_b)))
                    n_u += len(idx_b)
                    del x, y, cov, loss_u, gs, gv
                u_cov = (u_acc / float(max(n_u, 1))).float()
                sec_u = time.time() - t0

                # --- (B) Compute v_qmap_clean on V=256 fold1 windows (dual_split ONLY) ---
                if self.cfg.mode == "dual_split":
                    t0 = time.time()
                    q_real_acc = torch.zeros(len(theta0), device=device, dtype=torch.float64)
                    q_self_acc = torch.zeros(len(theta0), device=device, dtype=torch.float64)
                    n_q_tot = len(self.qmap_df)
                    for bi in range(0, n_q_tot, self.cfg.qmap_batch_size):
                        sub = self.qmap_df.iloc[bi:bi + self.cfg.qmap_batch_size]
                        xs, ys, ms = [], [], []
                        for row_i, r in sub.iterrows():
                            item = self.steer_ds[int(r["valid_ds_idx"])]
                            xs.append(item.sequence)
                            ys.append(item.coverage_targets)
                            ms.append(self.qmap_gv_masks[row_i])
                        x = torch.stack(xs, dim=0).to(device=device, dtype=torch.float32)
                        y = torch.stack(ys, dim=0).to(device=device, dtype=torch.float32)
                        m = torch.as_tensor(np.stack(ms, axis=0), device=device, dtype=torch.float32)
                        with torch.autocast(device_type=device.type, enabled=False):
                            cov = mf(x).float()
                            with torch.no_grad():
                                zy = self.qmap_loss._mapped(y)
                            cov_d = cov.detach().requires_grad_(True)
                            zp_d = self.qmap_loss._mapped(cov_d)
                            l_real = qmap_masked_proj_loss(self.qmap_loss, zp_d, zy, m, self_mode=False)
                            l_self = qmap_masked_proj_loss(self.qmap_loss, zp_d, zy, m, self_mode=True)
                            g_real_out = torch.autograd.grad(l_real, cov_d, retain_graph=True)[0].detach()
                            g_self_out = torch.autograd.grad(l_self, cov_d, retain_graph=False)[0].detach()
                            del cov_d, zp_d, l_real, l_self

                            gs_r = torch.autograd.grad(
                                cov, trunk_params, grad_outputs=g_real_out, retain_graph=True, allow_unused=True
                            )
                            gv_r = torch.cat(
                                [(torch.zeros_like(p) if g is None else g).double().reshape(-1) for g, p in zip(gs_r, trunk_params)]
                            )
                            gs_s = torch.autograd.grad(
                                cov, trunk_params, grad_outputs=g_self_out, retain_graph=False, allow_unused=True
                            )
                            gv_s = torch.cat(
                                [(torch.zeros_like(p) if g is None else g).double().reshape(-1) for g, p in zip(gs_s, trunk_params)]
                            )
                        q_real_acc.add_(gv_r, alpha=float(len(sub)))
                        q_self_acc.add_(gv_s, alpha=float(len(sub)))
                        del x, y, m, cov, zy, g_real_out, g_self_out, gs_r, gv_r, gs_s, gv_s
                    v_qmap_raw = (q_real_acc / float(max(n_q_tot, 1))).float()
                    v_qmap_self = (q_self_acc / float(max(n_q_tot, 1))).float()
                    v_qmap_clean, qmap_orth_cos = project_orth_f64(
                        v_qmap_raw, [u_cov, v_qmap_self], max_cos_tol=1e-6
                    )
                    cos_vqmap_prev = (
                        float("nan") if self.v_qmap_prev is None else cos_f64(v_qmap_clean, self.v_qmap_prev.to(device))
                    )
                    sec_qmap = time.time() - t0
                else:
                    v_qmap_clean = None
                    qmap_orth_cos = []
                    cos_vqmap_prev = float("nan")
                    sec_qmap = 0.0

                # --- (C) Compute v_eqtl_clean on V=1,024 folds 2..9 PIP>=0.9 pairs + EMA ---
                t0 = time.time()
                eq_sub = self._next_eqtl_rows(self.cfg.n_eqtl_pairs)
                tr_bed = self.train_eval_ds.seqs_bed.iloc[self.train_eval_ds.seq_indexes].reset_index(drop=True)
                pair_items = []
                for wi, wgrp in eq_sub.groupby("train_ds_idx", sort=False):
                    w = tr_bed.iloc[int(wi)]
                    w_start = int(w["start"])
                    x_st = self.train_eval_ds[int(wi)].sequence
                    for r in wgrp.itertuples():
                        i0 = int(r.pos) - 1 - w_start
                        if not (0 <= i0 < x_st.shape[1]):
                            continue
                        if x_st[BASE[r.ref], i0] == 1:
                            x_ref = x_st
                            x_alt = x_st.clone()
                            x_alt[:, i0] = 0
                            x_alt[BASE[r.alt], i0] = 1
                        elif x_st[BASE[r.alt], i0] == 1:
                            x_alt = x_st
                            x_ref = x_st.clone()
                            x_ref[:, i0] = 0
                            x_ref[BASE[r.ref], i0] = 1
                        else:
                            continue
                        ex_s, ex_e = self.gene_exons[str(r.gene)]
                        b_list = [
                            np.arange(
                                max(0, (int(s) - w_start) // self.pool_width),
                                min(self.target_length, -(-(int(e) - w_start) // self.pool_width)),
                            )
                            for s, e in zip(ex_s, ex_e)
                        ]
                        bi_np = np.unique(np.concatenate(b_list))
                        if len(bi_np) == 0:
                            continue
                        tissues = str(r.tissues).split(",")
                        tl_list = [self.gtex_tracks[tissue_key(t)] for t in tissues]
                        w_map: dict[int, float] = {}
                        for tl in tl_list:
                            wt = 1.0 / (len(tl_list) * len(tl))
                            for idx_t in tl:
                                w_map[int(idx_t)] = w_map.get(int(idx_t), 0.0) + wt
                        ti_np = np.array(sorted(w_map.keys()), dtype=np.int64)
                        w_np = np.array([w_map[k] for k in ti_np], dtype=np.float32)
                        use_rc = (det_u64(f"strand|{r.pair_job_key}") & 1) == 1
                        pair_items.append({
                            "x_ref": x_ref, "x_alt": x_alt, "use_rc": use_rc,
                            "ti_np": ti_np, "bi_np": bi_np, "w_np": w_np,
                            "afc_mean": float(r.afc_mean), "target_len": self.target_length,
                        })

                with torch.autocast(device_type=device.type, enabled=False):
                    v_eqtl_raw, v_eqtl_self, n_eqtl_active, n_eqtl_scored = compute_eqtl_batched_grads(
                        mf,
                        trunk_params,
                        pair_items,
                        self.targets_df,
                        self.strand_pair,
                        device,
                        margin=self.cfg.eqtl_margin,
                        fwd_batch_pairs=self.cfg.eqtl_fwd_pairs,
                        bwd_batch_pairs=self.cfg.eqtl_bwd_pairs,
                    )
                del pair_items
                v_eqtl_clean, _ = project_orth_f64(
                    v_eqtl_raw, [u_cov, v_eqtl_self], max_cos_tol=1e-6
                )
                if self.v_eqtl_ema is None:
                    v_eqtl_blend = v_eqtl_clean
                else:
                    beta = float(self.cfg.eqtl_ema_beta)
                    v_eqtl_blend = beta * self.v_eqtl_ema.to(device) + (1.0 - beta) * v_eqtl_clean
                v_eqtl_ema, eqtl_orth_cos = project_orth_f64(
                    v_eqtl_blend, [u_cov, v_eqtl_self], max_cos_tol=1e-6
                )
                cos_veqtl_raw_ema = cos_f64(v_eqtl_clean, v_eqtl_ema)
                cos_veqtl_prev = (
                    float("nan") if self.v_eqtl_prev is None else cos_f64(v_eqtl_ema, self.v_eqtl_prev.to(device))
                )
                sec_eqtl = time.time() - t0

                # --- (D) Central FD Jv in strict IEEE fp32 on n_fd_windows folds 2..9 windows ---
                t0 = time.time()
                if device.type == "cuda":
                    if self.cfg.enforce_ieee_triton:
                        PB.strict_fp32()
                    else:
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                        torch.set_float32_matmul_precision("highest")

                fd_wins = self._next_train_windows(self.cfg.n_fd_windows)
                if self.cfg.mode == "dual_split":
                    dirs_fd = {"qmap": v_qmap_clean, "eqtl": v_eqtl_ema}
                else:
                    dirs_fd = {"eqtl": v_eqtl_ema}
                s_qmap_chunks, s_eqtl_chunks = [], []
                fd_chk = None

                with torch.autocast(device_type=device.type, enabled=False):
                    for bi in range(0, len(fd_wins), self.cfg.fd_batch_size):
                        idx_b = fd_wins[bi:bi + self.cfg.fd_batch_size]
                        bd = BatchData.collate([self.train_eval_ds[int(j)] for j in idx_b])
                        x = bd.sequence.to(device=device, dtype=torch.float32)
                        y = bd.coverage_targets.to(device=device, dtype=torch.float32)
                        scores, _ = PB.window_scores(
                            mf, fp, theta0, x, y, self.tree_loss_fd, module.target_w[self.di],
                            dirs_fd, self.cfg.fd_eps_rel,
                        )
                        if bi == 0:
                            fd_chk = PB.check_sum(
                                fp, x, y, self.tree_loss_fd, module.target_w[self.di],
                                dirs_fd, scores, mf,
                            )
                        if "qmap" in scores:
                            s128_q = PB.sum_bins(scores["qmap"], BIN128)  # (B, 768, 4096)
                            s17_q = torch.einsum("gt,btl->blg", self.group_mean_mat_t, s128_q).float()
                            s_qmap_chunks.append(s17_q.cpu())
                            del s128_q, s17_q
                        s128_e = PB.sum_bins(scores["eqtl"], BIN128)
                        s17_e = torch.einsum("gt,btl->blg", self.group_mean_mat_t, s128_e).float()
                        s_eqtl_chunks.append(s17_e.cpu())
                        del x, y, scores, s128_e, s17_e

                if not torch.equal(fp.flat(), theta0):
                    raise RuntimeError("DualMWNSteering: trunk parameters drifted during FD Jv!")
                fd_rel_e = float(fd_chk["eqtl"]["rel_diff"])
                if self.cfg.mode == "dual_split":
                    fd_rel_q = float(fd_chk["qmap"]["rel_diff"])
                    if max(fd_rel_q, fd_rel_e) > self.cfg.max_fd_rel_err:
                        raise RuntimeError(
                            f"FD sum-check failed: qmap={fd_rel_q:.4f}, eqtl={fd_rel_e:.4f} > {self.cfg.max_fd_rel_err}"
                        )
                else:
                    fd_rel_q = float("nan")
                    if fd_rel_e > self.cfg.max_fd_rel_err:
                        raise RuntimeError(
                            f"FD sum-check failed: eqtl={fd_rel_e:.4f} > {self.cfg.max_fd_rel_err}"
                        )
                sec_fd = time.time() - t0

                # --- (E) Fit Annotation-Input MWN (200 full-batch Adam steps) ---
                t0 = time.time()
                rows_fd = torch.as_tensor(fd_wins, dtype=torch.long)
                x_fd = self.features_z_fp16[rows_fd].reshape(-1, self.n_feat).to(device=device, dtype=torch.float32)
                nm_fd = (~self.lowmap_mask[rows_fd]).reshape(-1).to(device=device)
                se_fd = torch.cat(s_eqtl_chunks, dim=0).reshape(-1, len(self.group_names)).to(device=device)

                if self.cfg.mode == "dual_split":
                    sq_fd = torch.cat(s_qmap_chunks, dim=0).reshape(-1, len(self.group_names)).to(device=device)
                    fit_stats = fit_assay_split_mwn(
                        self.mwn,
                        x_fd,
                        nm_fd,
                        sq_fd,
                        se_fd,
                        self.group_to_assay_t,
                        self.group_counts_t,
                        lambda_reg=self.cfg.lambda_reg,
                        steps=self.cfg.mwn_steps,
                        lr=self.cfg.mwn_lr,
                        lowmap_val=self.cfg.lowmap_weight,
                    )
                    del sq_fd
                else:
                    fit_stats = fit_single_mwn(
                        self.mwn,
                        x_fd,
                        nm_fd,
                        se_fd,
                        self.group_to_assay_t,
                        self.group_counts_t,
                        lambda_reg=self.cfg.lambda_reg,
                        steps=self.cfg.mwn_steps,
                        lr=self.cfg.mwn_lr,
                        lowmap_val=self.cfg.lowmap_weight,
                    )
                del x_fd, nm_fd, se_fd, s_qmap_chunks, s_eqtl_chunks

                # --- (F) Exact corpus-wide normalization & rich logging ---
                corpus_stats, bin8_df = self._compute_corpus_norm_and_stats()
                sec_mwn = time.time() - t0

            # Update persistent state
            if v_qmap_clean is not None:
                self.v_qmap_prev = v_qmap_clean.detach().cpu()
            self.v_eqtl_ema = v_eqtl_ema.detach().cpu()
            self.v_eqtl_prev = v_eqtl_ema.detach().cpu()
            self.last_refresh_epoch = int(epoch)

            rec = {
                "epoch": int(epoch),
                "n_eqtl_active": int(n_eqtl_active),
                "eqtl_active_frac": float(n_eqtl_active) / float(max(n_eqtl_scored, 1)),
                "cos_vqmap_prev": cos_vqmap_prev,
                "cos_veqtl_prev": cos_veqtl_prev,
                "cos_veqtl_raw_vs_ema": cos_veqtl_raw_ema,
                "abs_cos_vqmap_u": qmap_orth_cos[0] if qmap_orth_cos else float("nan"),
                "abs_cos_vqmap_self": qmap_orth_cos[1] if qmap_orth_cos else float("nan"),
                "abs_cos_veqtl_u": eqtl_orth_cos[0],
                "abs_cos_veqtl_self": eqtl_orth_cos[1],
                "fd_sumcheck_qmap": fd_rel_q,
                "fd_sumcheck_eqtl": fd_rel_e,
                **fit_stats,
                **corpus_stats,
                "seconds_u": round(sec_u, 2),
                "seconds_qmap": round(sec_qmap, 2),
                "seconds_eqtl": round(sec_eqtl, 2),
                "seconds_fd": round(sec_fd, 2),
                "seconds_mwn": round(sec_mwn, 2),
                "seconds_total": round(time.time() - t_all, 2),
            }
            self._write_logs(epoch, rec, bin8_df)
            orth_max = max(qmap_orth_cos + eqtl_orth_cos)
            fd_str = f"({fd_rel_q:.3e},{fd_rel_e:.3e})" if self.cfg.mode == "dual_split" else f"{fd_rel_e:.3e}"
            print(
                f"[DualMWN:{self.cfg.mode} ep={epoch}] done in {rec['seconds_total']:.1f}s "
                f"(u={sec_u:.1f}s qmap={sec_qmap:.1f}s eqtl={sec_eqtl:.1f}s[act={n_eqtl_active}/{n_eqtl_scored}] "
                f"fd={sec_fd:.1f}s mwn={sec_mwn:.1f}s) | "
                f"orth_max={orth_max:.2e} fd_err={fd_str} | "
                f"ESS={rec['ess_all']:.4f} sat={rec['sat_frac']*100:.2f}% "
                f"w=[{rec['w_p05']:.2f}..{rec['w_p95']:.2f}] r_prev={rec['r_w_prev_all']:.3f}",
                flush=True,
            )
            return rec
        finally:
            # Always restore exact trunk weights, buffers, and TF32 flags
            fp.set(theta0)
            with torch.no_grad():
                for k, b in model.named_buffers():
                    b.copy_(buffers[k])
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
                torch.set_float32_matmul_precision(prev_fp32_prec)
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _compute_corpus_norm_and_stats(self, chunk_wins: int = 512) -> tuple[dict[str, float], pd.DataFrame]:
        """Exact 2-pass corpus normalization over ALL 16,199 folds 2..9 training windows.
        Sets `self.corpus_mean_z` and `self.corpus_mean_w` so per-assay mean(w) = 1.000000."""
        device = self.device
        n_assays = len(ASSAY_NAMES)
        n_groups = len(self.group_names)
        gc_t = self.group_counts_t
        g2a_t = self.group_to_assay_t

        # Pass 1: exact corpus mean_z per assay family
        z_sum = torch.zeros(n_assays, device=device, dtype=torch.float64)
        z_den = torch.zeros(n_assays, device=device, dtype=torch.float64)
        for i0 in range(0, self.n_cache_win, chunk_wins):
            i1 = min(i0 + chunk_wins, self.n_cache_win)
            xf = self.features_z_fp16[i0:i1].reshape(-1, self.n_feat).to(device=device, dtype=torch.float32)
            nm = (~self.lowmap_mask[i0:i1]).reshape(-1).to(device=device)
            z = self.mwn(xf)  # (N, 17)
            wc = nm.float().unsqueeze(1) * gc_t.unsqueeze(0)
            for a in range(n_assays):
                gm = g2a_t == a
                z_sum[a] += (z[:, gm].double() * wc[:, gm].double()).sum()
                z_den[a] += wc[:, gm].double().sum()
        mean_z = (z_sum / z_den.clamp_min(1.0)).float()
        self.corpus_mean_z.copy_(mean_z)

        # Pass 2: exact corpus mean_w_raw, sat_frac per assay family
        w_sum = torch.zeros(n_assays, device=device, dtype=torch.float64)
        sat_sum = torch.zeros((), device=device, dtype=torch.float64)
        tot_den = torch.zeros((), device=device, dtype=torch.float64)
        for i0 in range(0, self.n_cache_win, chunk_wins):
            i1 = min(i0 + chunk_wins, self.n_cache_win)
            xf = self.features_z_fp16[i0:i1].reshape(-1, self.n_feat).to(device=device, dtype=torch.float32)
            nm = (~self.lowmap_mask[i0:i1]).reshape(-1).to(device=device)
            z = self.mwn(xf)
            zc = z - mean_z[g2a_t]
            th = torch.tanh(zc)
            w_raw = torch.exp(LN2 * th)
            wc = nm.float().unsqueeze(1) * gc_t.unsqueeze(0)
            sat_sum += ((th.abs() > 0.95).double() * wc.double()).sum()
            tot_den += wc.double().sum()
            for a in range(n_assays):
                gm = g2a_t == a
                w_sum[a] += (w_raw[:, gm].double() * wc[:, gm].double()).sum()
        mean_w = (w_sum / z_den.clamp_min(1.0)).float()
        self.corpus_mean_w.copy_(mean_w)

        # Pass 3: verify exact mean(w)=1.0, compute full-corpus ESS, bin8 x assay/group means
        w1_all = w2_all = den_all = 0.0
        w1_nc = w2_nc = den_nc = 0.0
        w1_ch = w2_ch = den_ch = 0.0
        assay_w_sum = np.zeros(n_assays, dtype=np.float64)
        assay_w_den = np.zeros(n_assays, dtype=np.float64)
        lowmap_w_sum = lowmap_w_cnt = 0.0
        b8_sum = np.zeros((len(BIN8_CLASSES), n_groups), dtype=np.float64)
        b8_cnt = np.zeros(len(BIN8_CLASSES), dtype=np.int64)

        nc_mask_t = torch.zeros(n_groups, device=device, dtype=torch.bool)
        nc_mask_t[torch.as_tensor(self.nonchip_group_idx, device=device, dtype=torch.long)] = True
        ch_mask_t = ~nc_mask_t

        for i0 in range(0, self.n_cache_win, chunk_wins):
            i1 = min(i0 + chunk_wins, self.n_cache_win)
            xf = self.features_z_fp16[i0:i1].reshape(-1, self.n_feat).to(device=device, dtype=torch.float32)
            nm = (~self.lowmap_mask[i0:i1]).reshape(-1).to(device=device)
            z = self.mwn(xf)
            w = apply_corpus_stabilization(
                z, nm, g2a_t, self.corpus_mean_z, self.corpus_mean_w, lowmap_val=self.cfg.lowmap_weight
            )
            wc = nm.double().unsqueeze(1) * gc_t.double().unsqueeze(0)
            wd = w.double()
            w1_all += float((wc * wd).sum().item())
            w2_all += float((wc * wd.pow(2)).sum().item())
            den_all += float(wc.sum().item())

            w1_nc += float((wc[:, nc_mask_t] * wd[:, nc_mask_t]).sum().item())
            w2_nc += float((wc[:, nc_mask_t] * wd[:, nc_mask_t].pow(2)).sum().item())
            den_nc += float(wc[:, nc_mask_t].sum().item())

            w1_ch += float((wc[:, ch_mask_t] * wd[:, ch_mask_t]).sum().item())
            w2_ch += float((wc[:, ch_mask_t] * wd[:, ch_mask_t].pow(2)).sum().item())
            den_ch += float(wc[:, ch_mask_t].sum().item())

            for a in range(n_assays):
                gm = g2a_t == a
                assay_w_sum[a] += float((wc[:, gm] * wd[:, gm]).sum().item())
                assay_w_den[a] += float(wc[:, gm].sum().item())

            lm_mask = ~nm
            if lm_mask.any():
                lowmap_w_sum += float(wd[lm_mask].sum().item())
                lowmap_w_cnt += float(lm_mask.sum().item() * n_groups)

            # bin8 x 17-group exact sums
            b8_c = torch.as_tensor(self.bin8_ids[i0:i1].reshape(-1), device=device, dtype=torch.long)
            for cid in range(len(BIN8_CLASSES)):
                cm = b8_c == cid
                c_n = int(cm.sum().item())
                if c_n > 0:
                    b8_cnt[cid] += c_n
                    b8_sum[cid] += wd[cm].sum(dim=0).cpu().numpy()

        per_assay_mean = assay_w_sum / np.maximum(assay_w_den, 1.0)
        for a, aname in enumerate(ASSAY_NAMES):
            if abs(per_assay_mean[a] - 1.0) > 1e-4:
                raise RuntimeError(
                    f"Per-assay mean(w) assertion failed for {aname}: {per_assay_mean[a]:.6f} != 1.0"
                )
        lowmap_w_mean = lowmap_w_sum / max(lowmap_w_cnt, 1.0)
        if lowmap_w_cnt > 0 and abs(lowmap_w_mean - self.cfg.lowmap_weight) > 1e-4:
            raise RuntimeError(
                f"Lowmap weight assertion failed: {lowmap_w_mean:.6f} != {self.cfg.lowmap_weight}"
            )

        # Quantiles & epoch-to-epoch r(w_ep, w_ep-1) on the fixed 500-window probe set
        pr_t = torch.as_tensor(self._probe_rows, dtype=torch.long)
        x_pr = self.features_z_fp16[pr_t].reshape(-1, self.n_feat).to(device=device, dtype=torch.float32)
        nm_pr = (~self.lowmap_mask[pr_t]).reshape(-1).to(device=device)
        z_pr = self.mwn(x_pr)
        w_pr = apply_corpus_stabilization(
            z_pr, nm_pr, g2a_t, self.corpus_mean_z, self.corpus_mean_w, lowmap_val=self.cfg.lowmap_weight
        )
        w_pr_np = w_pr.cpu().numpy()
        nm_pr_np = nm_pr.cpu().numpy()
        w_nm_vals = w_pr_np[nm_pr_np]
        w_min, w_p05, w_p95, w_max = [float(v) for v in np.percentile(w_nm_vals, [0, 5, 95, 100])]

        def _wcorr(a_arr: np.ndarray, b_arr: np.ndarray, g_idx: np.ndarray) -> float:
            wt = (nm_pr_np.astype(np.float64)[:, None] * self.group_counts[g_idx].astype(np.float64)[None, :]).ravel()
            aa = a_arr[:, g_idx].astype(np.float64).ravel()
            bb = b_arr[:, g_idx].astype(np.float64).ravel()
            ws = wt.sum()
            ma, mb = (wt * aa).sum() / ws, (wt * bb).sum() / ws
            da, db = aa - ma, bb - mb
            va, vb = (wt * da * da).sum() / ws, (wt * db * db).sum() / ws
            if va < 1e-24 or vb < 1e-24:
                return float("nan")
            return float(((wt * da * db).sum() / ws) / math.sqrt(va * vb))

        if self.w_probe_prev is None:
            r_all = r_nc = r_ch = float("nan")
        else:
            r_all = _wcorr(w_pr_np, self.w_probe_prev, np.arange(n_groups))
            r_nc = _wcorr(w_pr_np, self.w_probe_prev, self.nonchip_group_idx)
            r_ch = _wcorr(w_pr_np, self.w_probe_prev, self.chip_group_idx)
        self.w_probe_prev = w_pr_np

        def _ess(s1, s2, dn):
            m1 = s1 / max(dn, 1.0)
            m2 = s2 / max(dn, 1.0)
            return float((m1 * m1) / max(m2, 1e-12))

        stats = {
            "ess_all": _ess(w1_all, w2_all, den_all),
            "ess_nonchip": _ess(w1_nc, w2_nc, den_nc),
            "ess_chip": _ess(w1_ch, w2_ch, den_ch),
            "sat_frac": float((sat_sum / tot_den.clamp_min(1.0)).item()),
            "w_min": w_min,
            "w_p05": w_p05,
            "w_p95": w_p95,
            "w_max": w_max,
            "lowmap_w": float(lowmap_w_mean),
            "r_w_prev_all": r_all,
            "r_w_prev_nonchip": r_nc,
            "r_w_prev_chip": r_ch,
        }
        for a, aname in enumerate(ASSAY_NAMES):
            stats[f"mean_w_{aname}"] = float(per_assay_mean[a])

        # Build exact bin8_ccre4 x assay & 17-group table
        rows_b8 = []
        for cid, cname in enumerate(BIN8_CLASSES):
            cnt = int(b8_cnt[cid])
            if cnt == 0:
                continue
            g_means = b8_sum[cid] / float(cnt)
            rec_b8 = {"region_class": cname, "n_bins": cnt}
            for a, aname in enumerate(ASSAY_NAMES):
                gm = self.group_to_assay == a
                gw = self.group_counts[gm].astype(np.float64)
                rec_b8[f"w_{aname}"] = float((g_means[gm] * gw).sum() / gw.sum())
            for gi, gname in enumerate(self.group_names):
                rec_b8[f"g_{gname}"] = float(g_means[gi])
            rows_b8.append(rec_b8)
        return stats, pd.DataFrame(rows_b8)

    def _write_logs(self, epoch: int, rec: dict[str, float], bin8_df: pd.DataFrame) -> None:
        if self.out_dir is None:
            return
        log_path = os.path.join(self.out_dir, "mwn_log.tsv")
        cols = list(rec.keys())
        new = not os.path.exists(log_path)
        with open(log_path, "a") as fh:
            if new:
                fh.write("\t".join(cols) + "\n")
            vals = []
            for k in cols:
                v = rec[k]
                if isinstance(v, int):
                    vals.append(str(v))
                elif isinstance(v, float):
                    vals.append("nan" if math.isnan(v) else f"{v:.6g}")
                else:
                    vals.append(str(v))
            fh.write("\t".join(vals) + "\n")
        bin8_df.to_csv(
            os.path.join(self.out_dir, f"mwn_weights_ep{epoch}.tsv"),
            sep="\t",
            index=False,
            float_format="%.5f",
        )
        # Save lightweight (~15 KB) per-refresh MWN snapshot for offline 18x17 analysis & parity checks
        snap_path = os.path.join(self.out_dir, f"mwn_state_ep{epoch}.pt")
        snap_tmp = f"{snap_path}.tmp"
        torch.save(
            {
                "epoch": int(epoch),
                "mode": self.cfg.mode,
                "mwn": {k: v.detach().cpu() for k, v in self.mwn.state_dict().items()},
                "corpus_mean_z": self.corpus_mean_z.detach().cpu(),
                "corpus_mean_w": self.corpus_mean_w.detach().cpu(),
                "group_names": list(self.group_names),
                "group_to_assay": self.group_to_assay.copy(),
                "group_counts": self.group_counts.copy(),
                "n_feat": int(self.n_feat),
                "lowmap_weight": float(self.cfg.lowmap_weight),
            },
            snap_tmp,
        )
        os.replace(snap_tmp, snap_path)

    # -- Checkpoint state ----------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "mode": self.cfg.mode,
            "mwn": self.mwn.state_dict(),
            "corpus_mean_z": self.corpus_mean_z.detach().cpu(),
            "corpus_mean_w": self.corpus_mean_w.detach().cpu(),
            "last_refresh_epoch": self.last_refresh_epoch,
            "v_qmap_prev": None if self.v_qmap_prev is None else self.v_qmap_prev.clone(),
            "v_eqtl_ema": None if self.v_eqtl_ema is None else self.v_eqtl_ema.clone(),
            "v_eqtl_prev": None if self.v_eqtl_prev is None else self.v_eqtl_prev.clone(),
            "w_probe_prev": None if self.w_probe_prev is None else self.w_probe_prev.copy(),
            "eqtl_perm": self._eqtl_perm.copy(),
            "eqtl_cursor": int(self._eqtl_cursor),
            "win_perm": self._win_perm.copy(),
            "win_cursor": int(self._win_cursor),
        }

    def load_state_dict(self, s: dict) -> None:
        saved_mode = s.get("mode", "dual_split")
        if saved_mode != self.cfg.mode:
            raise ValueError(
                f"DualMWNSteering mode mismatch on resume: ckpt={saved_mode!r}, cfg={self.cfg.mode!r}"
            )
        self.mwn.load_state_dict(s["mwn"])
        self.mwn.eval()
        self.corpus_mean_z.copy_(s["corpus_mean_z"].to(self.device))
        self.corpus_mean_w.copy_(s["corpus_mean_w"].to(self.device))
        self.last_refresh_epoch = int(s["last_refresh_epoch"])
        self.v_qmap_prev = s.get("v_qmap_prev")
        self.v_eqtl_ema = s.get("v_eqtl_ema")
        self.v_eqtl_prev = s.get("v_eqtl_prev")
        self.w_probe_prev = s.get("w_probe_prev")
        self._eqtl_perm = s["eqtl_perm"].copy()
        self._eqtl_cursor = int(s["eqtl_cursor"])
        self._win_perm = s["win_perm"].copy()
        self._win_cursor = int(s["win_cursor"])
