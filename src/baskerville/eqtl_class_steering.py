"""Online class-level distal eQTL steering via capped-margin loss L_margin (hound_train_pl only).

Steers a (num_classes x num_groups) bin-weight table W on the weighted dataset (hg38)
using the trunk-parameter gradient of a capped-margin distal eQTL loss computed strictly
on training-fold (folds 2-9) distal in-cCRE SuSiE PIP >= 0.9 pairs.

Hygiene guarantees:
- Test fold (fold 0) is NEVER opened or referenced.
- Validation fold (fold 1) is NEVER used for gradients or weight updates; an optional
  ``val_pairs_tsv`` (checked to contain valid fold only) is scored strictly read-only
  under ``torch.no_grad()`` at epoch end for monitoring.
- Pinned classes (default: ``("lowmap",)``) stay pinned at weight 1.0 and are excluded
  from dynamic updates.
- Plain global bin-weight normalization: ``mean(w) = 1.0`` across all hg38 training
  (bin, track) pairs, with dynamic cells bounded in ``[lo, hi]`` (default ``[0.25, 4.0]``).
  No extra loss-scale rescaling.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import time
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from baskerville import dataset, dna, loss_weights, metrics, region_steering as RS

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


@dataclasses.dataclass
class EqtlSteeringConfig:
    pairs_tsv: str
    val_pairs_tsv: str | None = None
    every: int = 50
    start_epoch: int = 1
    start_step: int = 0
    batch_pairs: int = 16
    margin: float = 0.01
    cap: float = 0.05
    ema_beta: float = 0.9
    eta: float = 0.0025
    calibration: int = 20
    lo: float = 0.25
    hi: float = 4.0
    pinned_classes: tuple[str, ...] = ("lowmap",)
    project_coverage: bool = True
    use_jvp: bool = False
    jvp_eps_rel: float = 1e-4
    norm_every: int = 8
    norm_beta: float = 0.8
    class_grad_bf16: bool = True
    calib_batch_size: int | None = 2
    eqtl_fwd_batch_size: int = 8
    eqtl_bwd_pairs_per_batch: int = 2
    val_eval_every_epochs: int = 1
    strict_fp32: bool = True
    disable_tf32: bool = False
    rc: bool = True
    seed: int = 1

    @classmethod
    def from_dict(cls, d: dict) -> EqtlSteeringConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"eqtl_class_steering: unknown keys {unknown}")
        c = cls(**d)
        if c.every < 1 or c.batch_pairs < 1 or c.calibration < 1:
            raise ValueError("eqtl_class_steering: every, batch_pairs, calibration >= 1")
        if c.margin <= 0 or c.cap <= 0:
            raise ValueError("eqtl_class_steering: margin and cap must be > 0")
        if not 0.0 <= c.ema_beta < 1.0:
            raise ValueError("eqtl_class_steering: ema_beta must be in [0, 1)")
        if not 0.0 <= c.norm_beta < 1.0:
            raise ValueError("eqtl_class_steering: norm_beta must be in [0, 1)")
        if not c.lo <= 1.0 <= c.hi:
            raise ValueError("eqtl_class_steering: need lo <= 1 <= hi")
        if c.norm_every < 1 or c.eqtl_fwd_batch_size < 1 or c.eqtl_bwd_pairs_per_batch < 1:
            raise ValueError("eqtl_class_steering: batch/interval sizes must be >= 1")
        c.pinned_classes = tuple(c.pinned_classes)
        return c


@dataclasses.dataclass
class EqtlPair:
    split: str
    window: int
    var_idx: int
    ref: str
    alt: str
    afc_mean: float
    sign_y: float
    exon_bins: np.ndarray  # int64
    track_indices: np.ndarray  # int64
    track_weights: np.ndarray  # float32


# -- pure math helpers ---------------------------------------------------------------


def capped_margin_loss(
    s_hat: torch.Tensor,
    sign_y: torch.Tensor,
    margin: float = 0.01,
    cap: float = 0.05,
) -> torch.Tensor:
    """L_margin(s_hat, y) = mean_p clip(m - sign(y_p) * s_hat_p, min=0, max=c)."""
    raw = margin - sign_y * s_hat
    return torch.clamp(raw, min=0.0, max=cap).mean()


def capped_margin_weights(
    s_hat: np.ndarray,
    sign_y: np.ndarray,
    margin: float = 0.01,
    cap: float = 0.05,
) -> tuple[np.ndarray, float, float]:
    """Exact per-pair d L_margin / d s_hat_p, scalar L_margin, and active fraction.

    Zero derivative when sign(y) * s_hat >= margin (already succeeded) OR
    sign(y) * s_hat <= margin - cap (capped wrong-sign outlier).
    """
    s = np.asarray(s_hat, dtype=np.float64)
    sgn = np.asarray(sign_y, dtype=np.float64)
    if len(s) == 0:
        return np.zeros(0, dtype=np.float64), float("nan"), 0.0
    raw = margin - sgn * s
    loss = float(np.clip(raw, 0.0, cap).mean())
    active = (raw > 0.0) & (raw < cap)
    w = np.where(active, -sgn / float(len(s)), 0.0)
    return w, loss, float(active.mean())


def _prep_untransform_params(targets_df: pd.DataFrame) -> dict[str, np.ndarray | None]:
    ss = targets_df["sum_stat"].astype(str).to_numpy()
    clip_soft = (
        targets_df["clip_soft"].to_numpy(dtype=np.float32)
        if "clip_soft" in targets_df.columns
        else None
    )
    return {
        "clip_soft": clip_soft,
        "sqrt_mask": np.array(["_sqrt" in s for s in ss], dtype=bool),
        "exp75_mask": np.array(["_exp75" in s for s in ss], dtype=bool),
    }


def untransform_diff_indexed(
    preds: torch.Tensor,
    ti: np.ndarray,
    ut_params: dict[str, np.ndarray | None],
) -> torch.Tensor:
    """Out-of-place, autograd-safe equivalent of dataset.untransform_preds for track subset ``ti``."""
    device, dtype = preds.device, preds.dtype
    y = preds
    cs_all = ut_params["clip_soft"]
    if cs_all is not None:
        cs = torch.as_tensor(cs_all[ti], device=device, dtype=dtype).unsqueeze(1)
        y = torch.where(y > cs, cs - 1.0 + (y - cs + 1.0) ** 2, y)
    sm = ut_params["sqrt_mask"][ti]
    if sm.any():
        m = torch.as_tensor(sm, device=device, dtype=torch.bool).unsqueeze(1)
        y = torch.where(m, -1.0 + (y + 1.0) ** 2, y)
    em = ut_params["exp75_mask"][ti]
    if em.any():
        m = torch.as_tensor(em, device=device, dtype=torch.bool).unsqueeze(1)
        y = torch.where(m, -1.0 + torch.clamp(y + 1.0, min=0.0) ** (4.0 / 3.0), y)
    return y


def _rna_scalar_and_adjoint(
    y_avg: torch.Tensor,
    ti: np.ndarray,
    bi: np.ndarray,
    w_tracks: np.ndarray,
    ut_params: dict[str, np.ndarray | None],
    need_grad: bool = True,
) -> tuple[float, torch.Tensor | None]:
    """Compute scalar f(y_avg) = sum_k w_k * log2(sum_b untransform(y[ti[k], bi[b]]) + 1)
    and optionally its sparse adjoint df / d y_avg[ti, bi]."""
    device = y_avg.device
    ti_t = torch.as_tensor(ti, device=device, dtype=torch.long)
    bi_t = torch.as_tensor(bi, device=device, dtype=torch.long)
    w_t = torch.as_tensor(w_tracks, device=device, dtype=torch.float32)
    sub = y_avg.index_select(0, ti_t).index_select(1, bi_t).detach()
    if not need_grad:
        with torch.no_grad():
            u = untransform_diff_indexed(sub.float(), ti, ut_params)
            s = torch.clamp(u.double().sum(dim=1), min=0.0)
            val = float((torch.log2(s + 1.0) * w_t.double()).sum().item())
        return val, None
    sub = sub.float().clone().requires_grad_(True)
    with torch.enable_grad():
        u = untransform_diff_indexed(sub, ti, ut_params)
        s = torch.clamp(u.sum(dim=1), min=0.0)
        val_t = (torch.log2(s + 1.0) * w_t).sum()
        (g_sub,) = torch.autograd.grad(val_t, sub)
    return float(val_t.detach().item()), g_sub.detach()


def _spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 0:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def _ess_metrics(
    w: np.ndarray, counts: np.ndarray, group_tracks: np.ndarray, free_mask: np.ndarray
) -> tuple[float, float]:
    """Return (ess_frac_over_all_bin_tracks, ess_over_free_cells)."""
    n = loss_weights.cell_counts(counts, group_tracks)
    p = n / max(n.sum(), 1.0)
    m1 = float((p * w).sum())
    m2 = float((p * (w ** 2)).sum())
    ess_frac = (m1 * m1) / max(m2, 1e-30)
    wf = w[free_mask].reshape(-1)
    ess_cells = float((wf.sum() ** 2) / max((wf ** 2).sum(), 1e-30))
    return ess_frac, ess_cells


class _FlatParams:
    def __init__(self, params: Sequence[torch.Tensor]):
        self.params = list(params)
        self.sizes = [p.numel() for p in self.params]

    def flat(self) -> torch.Tensor:
        return torch.cat([p.detach().float().reshape(-1) for p in self.params])

    def chunks(self, vec: torch.Tensor) -> list[torch.Tensor]:
        return [c.view_as(p) for c, p in zip(torch.split(vec, self.sizes), self.params)]

    @torch.no_grad()
    def set(self, vec: torch.Tensor) -> None:
        for p, c in zip(self.params, self.chunks(vec)):
            p.copy_(c.to(p.dtype))


def _fd_jvp(model_fn, fp: _FlatParams, theta0: torch.Tensor, v: torch.Tensor, eps: float) -> torch.Tensor:
    """Central finite difference [f(theta0 + eps v) - f(theta0 - eps v)] / (2 eps)."""
    with torch.no_grad():
        fp.set(theta0 + eps * v)
        fplus = model_fn().float()
        fp.set(theta0 - eps * v)
        fminus = model_fn().float()
        fp.set(theta0)
    return (fplus - fminus) / (2.0 * eps)


def _project_out(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    v64, u64 = v.double(), u.double()
    return (v64 - ((v64 @ u64) / (u64 @ u64).clamp_min(1e-30)) * u64).float()


def _parse_int_list(s: str) -> np.ndarray:
    return np.fromstring(str(s), sep=",", dtype=np.int64)


def _parse_float_list(s: str) -> np.ndarray:
    return np.fromstring(str(s), sep=",", dtype=np.float32)


def load_eqtl_pairs_tsv(
    path: str, allowed_splits: set[str], forbidden_splits: set[str], role: str
) -> list[EqtlPair]:
    """Load pre-verified eQTL pair manifest and strictly enforce fold hygiene."""
    df = pd.read_csv(path, sep="\t", dtype={"split": str, "ref": str, "alt": str})
    if df.empty:
        raise ValueError(f"eqtl_class_steering ({role}): {path} is empty")
    present = set(df["split"].unique())
    bad_forbid = sorted(present & forbidden_splits)
    if bad_forbid:
        raise ValueError(
            f"eqtl_class_steering HYGIENE VIOLATION ({role}): forbidden splits {bad_forbid} in {path}"
        )
    bad_other = sorted(present - allowed_splits)
    if bad_other:
        raise ValueError(
            f"eqtl_class_steering ({role}): splits {bad_other} outside allowed {sorted(allowed_splits)} in {path}"
        )
    pairs: list[EqtlPair] = []
    for r in df.itertuples(index=False):
        eb = _parse_int_list(r.exon_bins)
        ti = _parse_int_list(r.track_indices)
        tw = _parse_float_list(r.track_weights)
        if len(eb) == 0 or len(ti) == 0 or len(ti) != len(tw):
            raise ValueError(f"eqtl_class_steering ({role}): malformed bins/tracks in {path}")
        afc = float(r.afc_mean)
        sgn = float(getattr(r, "sign_y", 1.0 if afc > 0 else -1.0))
        pairs.append(
            EqtlPair(
                split=str(r.split),
                window=int(r.window),
                var_idx=int(r.var_idx_in_win),
                ref=str(r.ref).upper(),
                alt=str(r.alt).upper(),
                afc_mean=afc,
                sign_y=sgn,
                exon_bins=eb,
                track_indices=ti,
                track_weights=tw,
            )
        )
    return pairs


def _place_ref_alt(x_stored: torch.Tensor, i0: int, ref: str, alt: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Place explicit REF and ALT alleles on stored major-allele background."""
    if ref not in BASE or alt not in BASE or not (0 <= i0 < x_stored.shape[1]):
        return None
    r_i, a_i = BASE[ref], BASE[alt]
    if x_stored[r_i, i0] == 1:
        x_alt = x_stored.clone()
        x_alt[:, i0] = 0
        x_alt[a_i, i0] = 1
        return x_stored, x_alt
    if x_stored[a_i, i0] == 1:
        x_ref = x_stored.clone()
        x_ref[:, i0] = 0
        x_ref[r_i, i0] = 1
        return x_ref, x_stored
    return None


@contextlib.contextmanager
def _strict_eval_context(
    model: torch.nn.Module,
    device: torch.device,
    strict_fp32: bool,
    disable_tf32: bool = False,
):
    """Run model in deterministic eval mode + fp32 (autocast disabled), restoring exact train state & buffers."""
    was_training = model.training
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    devices = [device] if device.type == "cuda" else []
    try:
        model.eval()
        if strict_fp32 and disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        with torch.random.fork_rng(devices=devices):
            with torch.autocast(device_type=device.type, enabled=not strict_fp32):
                yield
    finally:
        with torch.no_grad():
            for k, b in model.named_buffers():
                b.copy_(buffers[k])
        model.train(was_training)
        if strict_fp32 and disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.set_float32_matmul_precision(prev_prec)


def _fold_roles(train_ds) -> tuple[set[str], set[str], set[str]]:
    """Return (train_splits, valid_splits, test_splits) from a fold-mode SeqDataset."""
    if train_ds.fold is None:
        return {"train"}, {"valid"}, {"test"}
    n_folds = dataset.discover_num_folds(train_ds.data_dir)
    s = dataset.compute_fold_splits(n_folds, train_ds.fold, getattr(train_ds, "cross", 0))
    train_sp = {f"fold{f}" for f in s["train"]}
    valid_sp = {f"fold{s['valid']}"}
    test_sp = {f"fold{s['test']}"}
    assert not (train_sp & valid_sp) and not (train_sp & test_sp) and not (valid_sp & test_sp)
    return train_sp, valid_sp, test_sp


# -- main class ----------------------------------------------------------------------


class EqtlClassSteering:
    """Online capped-margin eQTL class-level steering for hound_train_pl."""

    def __init__(
        self,
        config: dict,
        lw,
        di: int,
        train_ds,
        loss_params: dict,
        device,
        out_dir: str | None = None,
    ):
        self.cfg = EqtlSteeringConfig.from_dict(config)
        self.di = di
        self.lw = lw
        self.device = device
        self.out_dir = out_dir

        if lw.class_weights[di] is None or lw.track_groups[di] is None:
            raise ValueError("eqtl_class_steering needs a per-group class table on its dataset")
        if loss_params.get("loss", "").lower() != "poisson_tree":
            raise ValueError("eqtl_class_steering is written for the poisson_tree loss")

        self.counts = np.asarray(lw.class_bin_counts[di], dtype=float)
        self.group_tracks = np.asarray(lw.group_tracks[di], dtype=float)
        w = lw.class_weights[di]
        self.shape = tuple(w.shape)
        self.class_names = list(train_ds.class_map.class_names)
        self.group_names = list(train_ds.class_map.group_names)

        # Identify pinned classes (e.g., lowmap) and active dynamic cells
        name_to_idx = {n: i for i, n in enumerate(self.class_names)}
        missing_pin = [n for n in self.cfg.pinned_classes if n not in name_to_idx]
        if missing_pin:
            raise ValueError(
                f"eqtl_class_steering: pinned_classes {missing_pin} not in {self.class_names}"
            )
        self.pinned_idx = tuple(sorted(name_to_idx[n] for n in self.cfg.pinned_classes))
        self.pinned_mask = np.zeros(self.shape[0], dtype=bool)
        for ci in self.pinned_idx:
            self.pinned_mask[ci] = True
        self.free_mask = ~self.pinned_mask

        n_cells = loss_weights.cell_counts(self.counts, self.group_tracks)
        self.all_cells = [
            (c, g)
            for c in range(self.shape[0])
            for g in range(self.shape[1])
            if n_cells[c, g] > 0
        ]
        self.dyn_cells = [(c, g) for c, g in self.all_cells if not self.pinned_mask[c]]
        if not self.dyn_cells:
            raise ValueError("eqtl_class_steering: no dynamic (unpinned) cells with training bins")

        # Enforce exact fold hygiene on steering and read-only validation manifests
        train_sp, valid_sp, test_sp = _fold_roles(train_ds)
        self.train_pairs = load_eqtl_pairs_tsv(
            self.cfg.pairs_tsv,
            allowed_splits=train_sp,
            forbidden_splits=valid_sp | test_sp,
            role="steer_train",
        )
        self.val_pairs: list[EqtlPair] | None = None
        if self.cfg.val_pairs_tsv:
            self.val_pairs = load_eqtl_pairs_tsv(
                self.cfg.val_pairs_tsv,
                allowed_splits=valid_sp,
                forbidden_splits=train_sp | test_sp,
                role="readonly_val",
            )

        # Open lightweight read-only eval SeqDatasets ONLY for splits actually used (never test_fold!)
        self.split_ds: dict[str, dataset.SeqDataset] = {}
        for sp in sorted({p.split for p in self.train_pairs}):
            assert sp not in test_sp and sp not in valid_sp
            self.split_ds[sp] = dataset.SeqDataset(
                train_ds.data_dir, split_label=sp, mode="eval", skip_genes=True
            )
        self.val_split_ds: dict[str, dataset.SeqDataset] = {}
        if self.val_pairs:
            for sp in sorted({p.split for p in self.val_pairs}):
                assert sp in valid_sp and sp not in test_sp
                self.val_split_ds[sp] = dataset.SeqDataset(
                    train_ds.data_dir, split_label=sp, mode="eval", skip_genes=True
                )

        self.ut_params = _prep_untransform_params(train_ds.targets_df)
        sp_arr = np.asarray(train_ds.strand_pair, dtype=np.int64)
        self.sp_np = sp_arr
        self.sp_t = torch.as_tensor(sp_arr, device=device, dtype=torch.long)
        self.target_length = int(train_ds.target_length)

        # Coverage losses for u (unweighted) and delta (weighted)
        self.unweighted_loss = metrics.PoissonTreeLoss(
            split_exp=loss_params.get("split_exp", 0),
            split_knee=loss_params.get("split_knee", 1),
            weight_range=loss_params.get("weight_range", 1),
            weight_exp=loss_params.get("weight_exp", 1),
            split_step=loss_params.get("split_step", 0),
        ).to(device)
        self.train_loss = RS.trainer_parse_loss(loss_params)
        self.train_loss.reduction = "none"

        # State (persisted in last.ckpt)
        self.log_w = torch.log(w.detach().double().cpu())
        for ci in self.pinned_idx:
            self.log_w[ci, :] = 0.0
        self.updates = 0
        self.calib: list[float] = []
        self.sigma: float | None = None
        self.hg_steps = 0
        self.pair_pass = 0
        self.pair_pos = 0
        self._pair_perm: np.ndarray | None = None
        self.v_ema: torch.Tensor | None = None  # CPU float32
        self.v_hat_prev: torch.Tensor | None = None  # CPU float32
        self.norm_ema: dict[tuple[int, int], float] = {}
        self.epoch_stats: dict[str, list[float]] = {
            "cos_v_prev": [],
            "cos_vema_prev": [],
            "active_frac": [],
            "l_margin": [],
        }

    # -- scheduling ------------------------------------------------------------------

    def due(self, di: int, global_step: int, epoch: int = 0) -> bool:
        if di != self.di:
            return False
        self.hg_steps += 1
        return (
            epoch >= self.cfg.start_epoch
            and global_step >= self.cfg.start_step
            and self.hg_steps % self.cfg.every == 0
        )

    def _next_pair_indices(self, n: int) -> list[int]:
        out: list[int] = []
        total = len(self.train_pairs)
        while len(out) < n:
            if self._pair_perm is None:
                rng = np.random.default_rng([self.cfg.seed, 909, self.pair_pass])
                self._pair_perm = rng.permutation(total)
            take = min(n - len(out), total - self.pair_pos)
            out.extend(self._pair_perm[self.pair_pos : self.pair_pos + take].tolist())
            self.pair_pos += take
            if self.pair_pos >= total:
                self.pair_pass += 1
                self.pair_pos = 0
                self._pair_perm = None
        return out

    # -- strict fp32 eQTL forward + backward -----------------------------------------

    def _predict_batch_rc_nograd(
        self, module, seqs: list[torch.Tensor], bs: int
    ) -> list[torch.Tensor]:
        """Strict-fp32 eval no-grad forward (+ RC if enabled) -> list of (T, L) GPU float32."""
        outs: list[torch.Tensor] = []
        di = self.di
        with torch.no_grad():
            for i in range(0, len(seqs), bs):
                chunk = torch.stack(seqs[i : i + bs], dim=0).to(
                    device=self.device, dtype=torch.float32
                )
                cov_f = RS.model_coverage(module, chunk, di).float()
                if self.cfg.rc:
                    cov_r = torch.flip(
                        RS.model_coverage(module, dna.torch_rc(chunk), di).float(), [2]
                    )[:, self.sp_t, :]
                    y_avg = 0.5 * (cov_f + cov_r)
                else:
                    y_avg = cov_f
                for j in range(y_avg.shape[0]):
                    outs.append(y_avg[j])
        return outs

    def _compute_eqtl_direction(
        self, module, params: list[torch.Tensor]
    ) -> tuple[torch.Tensor | None, float, float, int]:
        """Sample V folds 2-9 pairs and return (v_raw, l_margin, active_frac, n_valid)."""
        idxs = self._next_pair_indices(self.cfg.batch_pairs)
        pairs = [self.train_pairs[i] for i in idxs]

        # Build deduplicated sequences for fast batched no-grad forward screening
        seq_list: list[torch.Tensor] = []
        valid_entries = []
        win_cache: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}
        for p in pairs:
            wkey = (p.split, p.window)
            if wkey not in win_cache:
                x_stored = self.split_ds[p.split][p.window].sequence
                idx_s = len(seq_list)
                seq_list.append(x_stored)
                win_cache[wkey] = (x_stored, idx_s)
            x_stored, idx_s = win_cache[wkey]
            placed = _place_ref_alt(x_stored, p.var_idx, p.ref, p.alt)
            if placed is None:
                continue
            x_ref, x_alt = placed
            if x_ref is x_stored:
                idx_ref = idx_s
                idx_alt = len(seq_list)
                seq_list.append(x_alt)
            else:
                idx_alt = idx_s
                idx_ref = len(seq_list)
                seq_list.append(x_ref)
            valid_entries.append((p, x_ref, x_alt, idx_ref, idx_alt))

        if not valid_entries:
            return None, float("nan"), 0.0, 0

        preds = self._predict_batch_rc_nograd(module, seq_list, self.cfg.eqtl_fwd_batch_size)

        s_hats = np.empty(len(valid_entries), dtype=np.float64)
        sign_ys = np.empty(len(valid_entries), dtype=np.float64)
        for k, (p, _, _, idx_ref, idx_alt) in enumerate(valid_entries):
            r_ref, _ = _rna_scalar_and_adjoint(
                preds[idx_ref], p.track_indices, p.exon_bins, p.track_weights, self.ut_params, need_grad=False
            )
            r_alt, _ = _rna_scalar_and_adjoint(
                preds[idx_alt], p.track_indices, p.exon_bins, p.track_weights, self.ut_params, need_grad=False
            )
            s_hats[k] = r_alt - r_ref
            sign_ys[k] = p.sign_y

        w_pairs, l_margin, active_frac = capped_margin_weights(
            s_hats, sign_ys, margin=self.cfg.margin, cap=self.cfg.cap
        )
        active_k = [k for k, w in enumerate(w_pairs) if w != 0.0]
        if not active_k:
            return None, l_margin, active_frac, len(valid_entries)

        # Compute sparse output adjoints ONLY for active pairs, then batched split-RC trunk backward
        active_items = []
        for k in active_k:
            p, x_ref, x_alt, idx_ref, idx_alt = valid_entries[k]
            _, g_ref = _rna_scalar_and_adjoint(
                preds[idx_ref], p.track_indices, p.exon_bins, p.track_weights, self.ut_params, need_grad=True
            )
            _, g_alt = _rna_scalar_and_adjoint(
                preds[idx_alt], p.track_indices, p.exon_bins, p.track_weights, self.ut_params, need_grad=True
            )
            active_items.append((p, x_ref, x_alt, float(w_pairs[k]), g_ref, g_alt))
        del preds

        v_acc = torch.zeros(
            sum(p.numel() for p in params), dtype=torch.float64, device=self.device
        )
        di = self.di
        L = self.target_length
        ppb = self.cfg.eqtl_bwd_pairs_per_batch
        rc_scale = 0.5 if self.cfg.rc else 1.0

        for start in range(0, len(active_items), ppb):
            chunk = active_items[start : start + ppb]
            seq_stack = []
            for p, x_ref, x_alt, _, _, _ in chunk:
                seq_stack.append(x_ref)
                seq_stack.append(x_alt)
                if self.cfg.rc:
                    seq_stack.append(dna.torch_rc(x_ref[None])[0])
                    seq_stack.append(dna.torch_rc(x_alt[None])[0])
            xb = torch.stack(seq_stack, dim=0).to(device=self.device, dtype=torch.float32)
            cov = RS.model_coverage(module, xb, di).float()
            stride = 4 if self.cfg.rc else 2
            surr = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            for j, (p, _, _, wp, g_ref, g_alt) in enumerate(chunk):
                base = j * stride
                ti_t = torch.as_tensor(p.track_indices, device=self.device, dtype=torch.long)
                bi_t = torch.as_tensor(p.exon_bins, device=self.device, dtype=torch.long)
                c_ref_f = cov[base].index_select(0, ti_t).index_select(1, bi_t)
                c_alt_f = cov[base + 1].index_select(0, ti_t).index_select(1, bi_t)
                term = (c_alt_f * g_alt).sum() - (c_ref_f * g_ref).sum()
                if self.cfg.rc:
                    ti_sp_t = torch.as_tensor(
                        self.sp_np[p.track_indices], device=self.device, dtype=torch.long
                    )
                    bi_flip_t = torch.as_tensor(
                        (L - 1) - p.exon_bins, device=self.device, dtype=torch.long
                    )
                    c_ref_r = cov[base + 2].index_select(0, ti_sp_t).index_select(1, bi_flip_t)
                    c_alt_r = cov[base + 3].index_select(0, ti_sp_t).index_select(1, bi_flip_t)
                    term = term + (c_alt_r * g_alt).sum() - (c_ref_r * g_ref).sum()
                surr = surr + (wp * rc_scale) * term
            g_chunk = RS.flat_grad(surr, params, retain_graph=False)
            v_acc.add_(g_chunk.double())
            del xb, cov, surr, g_chunk

        return v_acc.float(), l_margin, active_frac, len(valid_entries)

    # -- main update -----------------------------------------------------------------

    def update(self, module, x, y, labels, bin_w, sample_w, step: int, epoch: int):
        t0 = time.time()
        model = module.model
        params = RS.trunk_parameters(model)

        with _strict_eval_context(
            model, x.device, self.cfg.strict_fp32, disable_tf32=self.cfg.disable_tf32
        ):
            v_raw, l_margin, active_frac, n_valid = self._compute_eqtl_direction(module, params)
            scores, meta = self._score_classes(
                module, params, x, y, labels, bin_w, sample_w, v_raw
            )

        moved = self._apply(scores)
        if x.device.type == "cuda":
            torch.cuda.synchronize(x.device)
        elapsed = time.time() - t0
        meta["l_margin"] = l_margin
        meta["active_frac"] = active_frac
        meta["n_valid"] = n_valid
        meta["seconds"] = elapsed

        if math.isfinite(meta["cos_v_prev"]):
            self.epoch_stats["cos_v_prev"].append(meta["cos_v_prev"])
        if math.isfinite(meta["cos_vema_prev"]):
            self.epoch_stats["cos_vema_prev"].append(meta["cos_vema_prev"])
        if math.isfinite(active_frac):
            self.epoch_stats["active_frac"].append(active_frac)
        if math.isfinite(l_margin):
            self.epoch_stats["l_margin"].append(l_margin)

        self._log_update(step, epoch, scores, meta, moved)
        return scores

    def _score_classes(self, module, params, x, y, labels, bin_w, sample_w, v_raw):
        di = self.di
        cbs = self.cfg.calib_batch_size
        if cbs is not None and cbs < x.shape[0]:
            x = x[:cbs]
            y = y[:cbs]
            labels = labels[:cbs]
            if bin_w is not None:
                bin_w = bin_w[:cbs]
            if sample_w is not None:
                sample_w = sample_w[:cbs]
        x_f = x.float()
        y_f = y.float()
        tg = self.lw.track_groups[di]

        # Decide whether to run exact 42-cell class_gradients to refresh ||g_cg||
        next_upd = self.updates + 1
        refresh_norms = (
            (not self.cfg.use_jvp)
            or (len(self.norm_ema) == 0)
            or (next_upd == 1)
            or (next_upd % self.cfg.norm_every == 0)
        )

        # Forward pass on calibration mini-batch (eval mode; bf16 autocast when class_grad_bf16=True & not use_jvp)
        use_bf16 = (
            self.cfg.class_grad_bf16
            and (not self.cfg.use_jvp)
            and getattr(module, "mix_dtype", torch.float32) != torch.float32
        )
        with torch.autocast(
            device_type=x.device.type,
            dtype=getattr(module, "mix_dtype", torch.bfloat16),
            enabled=use_bf16,
        ):
            cov = RS.model_coverage(module, x_f, di)
            loss_unw = self.unweighted_loss(cov, y_f, module.target_w[di])
            per = self.train_loss(cov, y_f, None, bin_weights=bin_w, sample_weights=sample_w)
            loss_w = metrics.weighted_reduce(per, module.target_w[di], "mean")

        u = RS.flat_grad(loss_unw, params, retain_graph=True)
        g_cov = RS.flat_grad(loss_w, params, retain_graph=True)
        delta = torch.autograd.grad(loss_w, cov, retain_graph=refresh_norms)[0].detach()

        # Project v_raw orthogonal to u and update EMA direction
        cos_v_u = float("nan")
        cos_v_prev = float("nan")
        cos_vema_prev = float("nan")
        v_raw_unit = None

        if v_raw is not None and float(v_raw.norm()) > 0.0:
            cos_v_u = RS.cosine(v_raw, u)
            v_raw_unit = v_raw / v_raw.norm().clamp_min(1e-30)
            v_proj = _project_out(v_raw, u) if self.cfg.project_coverage else v_raw
            n_vp = float(v_proj.norm())
            if n_vp > 0.0:
                v_hat = (v_proj / n_vp).detach()
                v_hat_cpu = v_hat.cpu()
                if self.v_hat_prev is not None:
                    cos_v_prev = RS.cosine(v_hat_cpu, self.v_hat_prev)
                self.v_hat_prev = v_hat_cpu
                if self.v_ema is None:
                    self.v_ema = v_hat_cpu.clone()
                else:
                    prev_ema = self.v_ema.clone()
                    b = self.cfg.ema_beta
                    self.v_ema = b * self.v_ema + (1.0 - b) * v_hat_cpu
                    cos_vema_prev = RS.cosine(self.v_ema, prev_ema)

        if self.v_ema is None:
            scores = {cell: float("nan") for cell in self.dyn_cells}
            return scores, {
                "cell_info": {},
                "cos_v_u": cos_v_u,
                "cos_v_prev": cos_v_prev,
                "cos_vema_prev": cos_vema_prev,
                "sum_check": float("nan"),
                "norm_refreshed": False,
            }

        v_ema_dev = self.v_ema.to(self.device)
        v_dir = _project_out(v_ema_dev, u) if self.cfg.project_coverage else v_ema_dev
        v_norm = float(v_dir.norm())
        if v_norm <= 0.0:
            scores = {cell: float("nan") for cell in self.dyn_cells}
            return scores, {
                "cell_info": {},
                "cos_v_u": cos_v_u,
                "cos_v_prev": cos_v_prev,
                "cos_vema_prev": cos_vema_prev,
                "sum_check": float("nan"),
                "norm_refreshed": False,
            }
        v_unit = v_dir / v_norm

        scores: dict[tuple[int, int], float] = {}
        cell_info: dict[tuple[int, int], dict[str, float]] = {}

        if refresh_norms:
            # Exact class gradients via output-gradient attribution (reusing RegionSteering logic)
            present_dyn = [
                cell for cell in self.dyn_cells if bool(RS.cell_mask(labels, tg, *cell).any())
            ]
            pm = torch.zeros_like(labels, dtype=torch.bool)
            for ci in self.pinned_idx:
                pm |= labels == ci
            has_pinned = bool(pm.any())
            g_sum = torch.zeros_like(g_cov)
            for idx_c, cell in enumerate(present_dyn):
                m = RS.cell_mask(labels, tg, *cell)
                keep = (idx_c < len(present_dyn) - 1) or has_pinned
                gc = RS.flat_grad(cov, params, grad_outputs=delta * m, retain_graph=keep)
                g_sum.add_(gc)
                gn = float(gc.norm())
                if gn > 0.0:
                    if cell not in self.norm_ema:
                        self.norm_ema[cell] = gn
                    else:
                        nb = self.cfg.norm_beta
                        self.norm_ema[cell] = nb * self.norm_ema[cell] + (1.0 - nb) * gn
                s = RS.cosine(gc, v_unit)
                scores[cell] = s
                cell_info[cell] = {
                    "score_unprojected": RS.cosine(gc, v_raw_unit) if v_raw_unit is not None else float("nan"),
                    "score_valcov": RS.cosine(gc, u),
                    "dot_jv": float(gc @ v_unit),
                    "grad_norm": gn,
                }
            for cell in self.dyn_cells:
                if cell not in scores:
                    scores[cell] = float("nan")
                    cell_info[cell] = {
                        "score_unprojected": float("nan"),
                        "score_valcov": float("nan"),
                        "dot_jv": float("nan"),
                        "grad_norm": float(self.norm_ema.get(cell, float("nan"))),
                    }
            if has_pinned:
                g_pin = RS.flat_grad(
                    cov, params, grad_outputs=delta * pm[:, None, :], retain_graph=False
                )
                g_sum.add_(g_pin)
            sum_check = float((g_sum - g_cov).norm() / g_cov.norm().clamp_min(1e-30))
            del cov, loss_w, loss_unw
        else:
            # Fast exact-identity path: g_cg . v_unit == sum_{(b,t,l) in cell} delta * (J v_unit)
            del cov, loss_w, loss_unw
            fp = _FlatParams(params)
            theta0 = fp.flat()
            eps = float(self.cfg.jvp_eps_rel * theta0.norm() / v_unit.norm().clamp_min(1e-30))
            jv = _fd_jvp(
                lambda: RS.model_coverage(module, x_f, di).float(), fp, theta0, v_unit, eps
            )
            dot_map = delta * jv
            total_dot_jv = float(dot_map.sum().item())
            exact_dot = float((g_cov @ v_unit).item())
            denom = max(float(dot_map.abs().sum().item()), abs(exact_dot), 1e-12)
            sum_check = abs(total_dot_jv - exact_dot) / denom

            for cell in self.dyn_cells:
                m = RS.cell_mask(labels, tg, *cell)
                if not bool(m.any()):
                    scores[cell] = float("nan")
                    cell_info[cell] = {
                        "score_unprojected": float("nan"),
                        "score_valcov": float("nan"),
                        "dot_jv": float("nan"),
                        "grad_norm": float(self.norm_ema.get(cell, float("nan"))),
                    }
                    continue
                dot_cg = float(dot_map[m].sum().item())
                gn = self.norm_ema.get(cell, 0.0)
                s = dot_cg / gn if gn > 0.0 else float("nan")
                scores[cell] = s
                cell_info[cell] = {
                    "score_unprojected": float("nan"),
                    "score_valcov": float("nan"),
                    "dot_jv": dot_cg,
                    "grad_norm": float(gn),
                }

        return scores, {
            "cell_info": cell_info,
            "cos_v_u": cos_v_u,
            "cos_v_prev": cos_v_prev,
            "cos_vema_prev": cos_vema_prev,
            "sum_check": sum_check,
            "norm_refreshed": refresh_norms,
        }

    def _apply(self, scores: dict[tuple[int, int], float]) -> bool:
        cells = [c for c in self.dyn_cells if math.isfinite(scores.get(c, float("nan")))]
        if not cells:
            return False
        s = np.array([scores[c] for c in cells], dtype=np.float64)
        centred = s - s.mean()
        self.updates += 1
        if self.sigma is None:
            self.calib.append(float(np.sqrt((centred ** 2).mean())))
            if len(self.calib) >= self.cfg.calibration:
                self.sigma = max(float(np.mean(self.calib)), 1e-12)
            return False
        if self.cfg.eta == 0:
            return False
        for c, d in zip(cells, centred):
            self.log_w[c] += self.cfg.eta * d / self.sigma
        for ci in self.pinned_idx:
            self.log_w[ci, :] = 0.0
        w = loss_weights.project_weights_global_pinned(
            torch.exp(self.log_w).numpy(),
            self.counts,
            self.group_tracks,
            self.cfg.lo,
            self.cfg.hi,
            pinned_classes=self.pinned_idx,
        )
        self.log_w = torch.log(torch.from_numpy(w))
        for ci in self.pinned_idx:
            self.log_w[ci, :] = 0.0
        with torch.no_grad():
            self.lw.class_weights[self.di].copy_(
                torch.from_numpy(w).to(self.lw.class_weights[self.di])
            )
        return True

    # -- read-only fold 1 epoch-end monitoring ---------------------------------------

    def _eval_readonly_val(self, module) -> dict[str, float]:
        """Score read-only fold 1 pairs under torch.no_grad() in strict fp32 + RC.

        Called at epoch end (already at Schedule-Free eval point & model.eval()).
        """
        if not self.val_pairs:
            return {
                "fold1_n_pairs": 0,
                "fold1_l_margin": float("nan"),
                "fold1_sign_agree": float("nan"),
                "fold1_sign_agree_ge1e3": float("nan"),
                "fold1_spearman": float("nan"),
                "fold1_rms_s_hat": float("nan"),
                "fold1_eval_sec": 0.0,
            }
        t0 = time.time()
        s_hats: list[float] = []
        afcs: list[float] = []
        signs: list[float] = []

        # Group by (split, window) so each stored window is predicted only once
        by_win: dict[tuple[str, int], list[EqtlPair]] = {}
        for p in self.val_pairs:
            by_win.setdefault((p.split, p.window), []).append(p)
        win_keys = sorted(by_win.keys())

        with _strict_eval_context(
            module.model, self.device, self.cfg.strict_fp32, disable_tf32=self.cfg.disable_tf32
        ):
            win_chunk = 4
            for ci in range(0, len(win_keys), win_chunk):
                batch_keys = win_keys[ci : ci + win_chunk]
                seq_list: list[torch.Tensor] = []
                entries = []
                for sp, wi in batch_keys:
                    x_stored = self.val_split_ds[sp][wi].sequence
                    idx_s = len(seq_list)
                    seq_list.append(x_stored)
                    var_cache: dict[tuple[int, str, str], tuple[int, int]] = {}
                    for p in by_win[(sp, wi)]:
                        vkey = (p.var_idx, p.ref, p.alt)
                        if vkey not in var_cache:
                            placed = _place_ref_alt(x_stored, p.var_idx, p.ref, p.alt)
                            if placed is None:
                                var_cache[vkey] = (-1, -1)
                            else:
                                x_ref, x_alt = placed
                                if x_ref is x_stored:
                                    idx_ref, idx_alt = idx_s, len(seq_list)
                                    seq_list.append(x_alt)
                                else:
                                    idx_alt, idx_ref = idx_s, len(seq_list)
                                    seq_list.append(x_ref)
                                var_cache[vkey] = (idx_ref, idx_alt)
                        idx_ref, idx_alt = var_cache[vkey]
                        if idx_ref >= 0:
                            entries.append((p, idx_ref, idx_alt))
                if not entries:
                    continue
                preds = self._predict_batch_rc_nograd(
                    module, seq_list, self.cfg.eqtl_fwd_batch_size
                )
                for p, idx_ref, idx_alt in entries:
                    r_ref, _ = _rna_scalar_and_adjoint(
                        preds[idx_ref],
                        p.track_indices,
                        p.exon_bins,
                        p.track_weights,
                        self.ut_params,
                        need_grad=False,
                    )
                    r_alt, _ = _rna_scalar_and_adjoint(
                        preds[idx_alt],
                        p.track_indices,
                        p.exon_bins,
                        p.track_weights,
                        self.ut_params,
                        need_grad=False,
                    )
                    s_hats.append(r_alt - r_ref)
                    afcs.append(p.afc_mean)
                    signs.append(p.sign_y)
                del preds

        s_arr = np.asarray(s_hats, dtype=np.float64)
        a_arr = np.asarray(afcs, dtype=np.float64)
        sgn_arr = np.asarray(signs, dtype=np.float64)
        _, l_margin, _ = capped_margin_weights(
            s_arr, sgn_arr, margin=self.cfg.margin, cap=self.cfg.cap
        )
        nz = s_arr != 0.0
        sign_agree = float(np.mean(np.sign(s_arr[nz]) == sgn_arr[nz])) if nz.any() else float("nan")
        ge = np.abs(s_arr) >= 1e-3
        sign_ge = float(np.mean(np.sign(s_arr[ge]) == sgn_arr[ge])) if ge.any() else float("nan")
        return {
            "fold1_n_pairs": int(len(s_arr)),
            "fold1_l_margin": l_margin,
            "fold1_sign_agree": sign_agree,
            "fold1_sign_agree_ge1e3": sign_ge,
            "fold1_spearman": _spearman_np(s_arr, a_arr),
            "fold1_rms_s_hat": float(np.sqrt(np.mean(s_arr ** 2))) if len(s_arr) else float("nan"),
            "fold1_eval_sec": time.time() - t0,
        }

    def on_epoch_end(self, module, epoch: int) -> None:
        """Log epoch-end 42 class weights, ESS, v_eQTL stability, and read-only fold 1 metrics."""
        if self.out_dir is None:
            return
        w = torch.exp(self.log_w).numpy()
        n = loss_weights.cell_counts(self.counts, self.group_tracks)
        global_mean_w = float((w * n).sum() / max(n.sum(), 1.0))
        lowmap_max_err = (
            float(np.max(np.abs(w[self.pinned_mask] - 1.0)))
            if self.pinned_mask.any()
            else 0.0
        )
        ess_frac, ess_cells = _ess_metrics(w, self.counts, self.group_tracks, self.free_mask)

        def _m(key: str) -> float:
            vals = self.epoch_stats[key]
            return float(np.mean(vals)) if vals else float("nan")

        if self.val_pairs and (epoch % self.cfg.val_eval_every_epochs == 0):
            vstats = self._eval_readonly_val(module)
        else:
            vstats = {
                "fold1_n_pairs": 0,
                "fold1_l_margin": float("nan"),
                "fold1_sign_agree": float("nan"),
                "fold1_sign_agree_ge1e3": float("nan"),
                "fold1_spearman": float("nan"),
                "fold1_rms_s_hat": float("nan"),
                "fold1_eval_sec": 0.0,
            }

        path = f"{self.out_dir}/steering_epoch.tsv"
        new = not os.path.exists(path)
        w_cols = [f"w_{self.class_names[c]}__{self.group_names[g]}" for c, g in self.dyn_cells]
        w_vals = [f"{w[c, g]:.6g}" for c, g in self.dyn_cells]
        with open(path, "a") as f:
            if new:
                f.write(
                    "epoch\tupdates\tess_frac\tess_cells\tglobal_mean_w\tlowmap_max_err"
                    "\tv_cos_prev_mean\tv_ema_cos_prev_mean\tactive_frac_mean\tl_margin_train_mean"
                    "\tfold1_n_pairs\tfold1_l_margin\tfold1_sign_agree\tfold1_sign_agree_ge1e3"
                    "\tfold1_spearman\tfold1_rms_s_hat\tfold1_eval_sec\t"
                    + "\t".join(w_cols)
                    + "\n"
                )
            f.write(
                f"{epoch}\t{self.updates}\t{ess_frac:.6g}\t{ess_cells:.6g}\t{global_mean_w:.8f}"
                f"\t{lowmap_max_err:.3e}\t{_m('cos_v_prev'):.6g}\t{_m('cos_vema_prev'):.6g}"
                f"\t{_m('active_frac'):.6g}\t{_m('l_margin'):.6g}"
                f"\t{vstats['fold1_n_pairs']}\t{vstats['fold1_l_margin']:.6g}"
                f"\t{vstats['fold1_sign_agree']:.6g}\t{vstats['fold1_sign_agree_ge1e3']:.6g}"
                f"\t{vstats['fold1_spearman']:.6g}\t{vstats['fold1_rms_s_hat']:.6g}"
                f"\t{vstats['fold1_eval_sec']:.2f}\t"
                + "\t".join(w_vals)
                + "\n"
            )
        for k in self.epoch_stats:
            self.epoch_stats[k].clear()

    # -- per-update logging ----------------------------------------------------------

    def _log_update(self, step: int, epoch: int, scores, meta: dict, moved: bool) -> None:
        if self.out_dir is None:
            return
        path = f"{self.out_dir}/steering.tsv"
        new = not os.path.exists(path)
        w = torch.exp(self.log_w).numpy()
        ess_frac, _ = _ess_metrics(w, self.counts, self.group_tracks, self.free_mask)
        cinfo = meta["cell_info"]
        with open(path, "a") as f:
            if new:
                f.write(
                    "update\tstep\tepoch\tclass\tgroup\tpinned\tweight\tscore"
                    "\tscore_unprojected\tscore_valcov\tdot_jv\tgrad_norm\tnorm_refreshed"
                    "\tess_frac\tactive_frac\tl_margin\tcos_v_u\tcos_v_prev\tcos_vema_prev"
                    "\tsigma\tmoved\tsum_check\tseconds\n"
                )
            for c, g in self.all_cells:
                pin = int(self.pinned_mask[c])
                s = float("nan") if pin else scores.get((c, g), float("nan"))
                ci = cinfo.get((c, g), {})
                f.write(
                    f"{self.updates}\t{step}\t{epoch}\t{self.class_names[c]}\t{self.group_names[g]}"
                    f"\t{pin}\t{w[c, g]:.6g}\t{s:.6g}"
                    f"\t{ci.get('score_unprojected', float('nan')):.6g}"
                    f"\t{ci.get('score_valcov', float('nan')):.6g}"
                    f"\t{ci.get('dot_jv', float('nan')):.6g}"
                    f"\t{ci.get('grad_norm', float('nan')):.6g}"
                    f"\t{int(meta['norm_refreshed'])}\t{ess_frac:.6g}"
                    f"\t{meta['active_frac']:.6g}\t{meta['l_margin']:.6g}"
                    f"\t{meta['cos_v_u']:.6g}\t{meta['cos_v_prev']:.6g}"
                    f"\t{meta['cos_vema_prev']:.6g}"
                    f"\t{'' if self.sigma is None else f'{self.sigma:.6g}'}"
                    f"\t{int(moved)}\t{meta['sum_check']:.3g}\t{meta['seconds']:.3f}\n"
                )

    # -- checkpoint state ------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "kind": "eqtl_class_steering_v1",
            "log_w": self.log_w.clone(),
            "updates": self.updates,
            "calib": list(self.calib),
            "sigma": self.sigma,
            "hg_steps": self.hg_steps,
            "pair_pass": self.pair_pass,
            "pair_pos": self.pair_pos,
            "v_ema": None if self.v_ema is None else self.v_ema.clone().cpu(),
            "v_hat_prev": None if self.v_hat_prev is None else self.v_hat_prev.clone().cpu(),
            "norm_ema": dict(self.norm_ema),
            "epoch_stats": {k: list(v) for k, v in self.epoch_stats.items()},
        }

    def load_state_dict(self, s: dict) -> None:
        if s.get("kind") != "eqtl_class_steering_v1":
            raise ValueError(f"eqtl_class_steering: unexpected checkpoint kind {s.get('kind')!r}")
        self.log_w = s["log_w"].clone().double().cpu()
        self.updates = int(s["updates"])
        self.calib = list(s["calib"])
        self.sigma = s["sigma"]
        self.hg_steps = int(s["hg_steps"])
        self.pair_pass = int(s["pair_pass"])
        self.pair_pos = int(s["pair_pos"])
        self._pair_perm = None
        self.v_ema = None if s.get("v_ema") is None else s["v_ema"].clone().float().cpu()
        self.v_hat_prev = (
            None if s.get("v_hat_prev") is None else s["v_hat_prev"].clone().float().cpu()
        )
        self.norm_ema = {tuple(k): float(v) for k, v in s.get("norm_ema", {}).items()}
        self.epoch_stats = {
            k: list(s.get("epoch_stats", {}).get(k, [])) for k in self.epoch_stats
        }
        with torch.no_grad():
            self.lw.class_weights[self.di].copy_(
                torch.exp(self.log_w).to(self.lw.class_weights[self.di])
            )
