"""Region-class loss weights steered by a validation target (hound_train_pl only).

The class table W (num_classes x num_groups: region class x assay group, the
``loss_weights`` table of the weighted dataset) multiplies the coverage loss's bins as
fixed bin weights do; this module moves W during training. Every ``every`` training
steps on the weighted dataset (after ``start_step``):

1. Steering direction v: the trunk gradient of a target on ``val_batches`` batches of
   the validation fold (never the test fold), drawn from a seeded permutation.
   Targets: ``tree`` (unweighted PoissonTreeLoss, all tracks: the control),
   ``deviation`` (deviation_loss.DeviationLoss on the RNA tracks, each sample its own
   group, centred within its targets.txt ``group``), ``qmap`` (QmapCrossTrackLoss
   restricted to the RNA groups). With ``project_coverage`` the component of v along
   u, the trunk gradient of the unweighted validation PoissonTreeLoss on the same
   batches, is removed.
2. Class gradients: on the current training batch, delta = dL_w/dyhat of the weighted
   coverage loss (qmap term excluded: it is not bin-weighted), and for each cell
   (c, g) the trunk gradient g_cg = J^T (delta * [bin in c, track in g]). The cells'
   gradients sum to the coverage loss's gradient exactly.
3. Score s_cg = cos(g_cg, v); cells without bins in the batch are skipped.
4. Update: log W_cg += eta * (s_cg - mean s) / sigma, then W is projected onto
   {lo <= W <= hi, mean 1 over all training (bin, track) pairs} (one scale for the
   whole table, so assay shares are free). sigma is the RMS of the centred scores
   over the first ``calibration`` updates, during which W does not move.

The forwards run in training mode (the gradient the optimizer would see) under a
forked RNG, and BatchNorm buffers are restored afterwards, so with eta = 0 training
is unchanged. Each update writes one row per cell to ``steering.tsv``: weight, score,
the unprojected score, |g_cg|, the cell's share of the trunk gradient
(g_cg . g / |g|^2, with g the gradient of the whole training loss incl. qmap) and the
group's share of the weighted loss.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from baskerville import deviation_loss, loss_weights, metrics
from baskerville.types import BatchData

TARGETS = ("tree", "deviation", "qmap")


@dataclasses.dataclass
class SteeringConfig:
    target: str
    every: int = 200
    start_step: int = 0
    calibration: int = 20
    eta: float = 0.01
    lo: float = 0.1
    hi: float = 10.0
    val_batches: int = 2
    project_coverage: bool = True
    seed: int = 0
    rna_groups: tuple = ("encode-rna", "gtex", "smart")
    rna_assay: str = "rna"
    deviation: dict = dataclasses.field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> SteeringConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"region_steering: unknown keys {unknown}")
        c = cls(**d)
        if c.target not in TARGETS:
            raise ValueError(f"region_steering.target must be one of {TARGETS}")
        if c.every < 1 or c.val_batches < 1 or c.calibration < 1:
            raise ValueError("region_steering: every, val_batches, calibration >= 1")
        if not c.lo <= 1.0 <= c.hi:
            raise ValueError("region_steering: need lo <= 1 <= hi")
        c.rna_groups = tuple(c.rna_groups)
        return c


def trunk_parameters(model) -> list:
    """The shared trunk's trainable parameters (heads are per track: excluded)."""
    params = [
        p for n, p in model.named_parameters() if n.startswith("trunk.") and p.requires_grad
    ]
    if not params:
        raise ValueError("region_steering: model has no trunk.* parameters")
    return params


def flat_grad(outputs, params, grad_outputs=None, retain_graph=True) -> torch.Tensor:
    """d(outputs)/d(params) as one float32 vector (zeros for unused parameters)."""
    grads = torch.autograd.grad(
        outputs,
        params,
        grad_outputs=grad_outputs,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    return torch.cat(
        [
            (torch.zeros_like(p) if g is None else g).float().reshape(-1)
            for g, p in zip(grads, params)
        ]
    )


def cell_mask(labels, track_groups, c: int, g: int):
    """(B, T, L) bool: bins of class c (labels B x L) in tracks of group g."""
    return (labels == c)[:, None, :] & (track_groups == g)[None, :, None]


def class_gradients(coverage, loss_w, params, labels, track_groups, cells):
    """{(c, g): trunk gradient of the weighted loss through cell (c, g)'s outputs}.

    Output-gradient attribution: with delta = dloss_w/dcoverage, g_cg = J^T (delta *
    mask_cg). The masks partition the outputs, so sum_cg g_cg = d(loss_w)/d(params).
    The graph of ``coverage`` is kept (retain_graph) for the caller."""
    delta = torch.autograd.grad(loss_w, coverage, retain_graph=True)[0]
    out = {}
    for c, g in cells:
        m = cell_mask(labels, track_groups, c, g)
        out[(c, g)] = flat_grad(coverage, params, grad_outputs=delta * m)
    return out


def cosine(a, b) -> float:
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return float("nan")
    return float(a @ b / (na * nb))


def rna_track_mask(targets_df, assay: str, groups) -> np.ndarray:
    sel = (targets_df["assay"].to_numpy() == assay) & targets_df["group"].isin(
        list(groups)
    ).to_numpy()
    if not sel.any():
        raise ValueError(f"region_steering: no {assay} tracks in groups {list(groups)}")
    return sel


def sample_groups(targets_df, assay: str, groups, strand_pair=None):
    """deviation_loss.AssayGroups per targets.txt group of ``assay``: each sample (a
    track, or a strand pair) is its own 'cell type', so a unit's deviation is the
    sample's log value minus the mean over the group's samples (the centring of
    hound_eval_genes' cell-specificity score)."""
    sp = np.arange(len(targets_df)) if strand_pair is None else np.asarray(strand_pair)
    df = targets_df.reset_index(drop=True).copy()
    sel = rna_track_mask(df, assay, groups)
    rep = np.minimum(np.arange(len(df)), sp)
    ids = df["identifier"].astype(str).to_numpy()
    cell_types = pd.DataFrame(
        {"identifier": ids[sel], "cell_type_group": ids[rep[sel]]}
    ).drop_duplicates("identifier")
    # one pseudo-assay per targets.txt group, so the centring is within each group
    df["assay"] = np.where(sel, assay + ":" + df["group"].astype(str), "other")
    names = [f"{assay}:{g}" for g in groups if (df["assay"] == f"{assay}:{g}").any()]
    return deviation_loss.assay_groups(df, cell_types, names, sp)


def restrict_qmap(fn: metrics.QmapCrossTrackLoss, groups) -> metrics.QmapCrossTrackLoss:
    """Keep only ``groups`` of a QmapCrossTrackLoss (other tracks weigh 0), each kept
    group still weighing 1 / (number of kept groups)."""
    keep = [i for i, n in enumerate(fn.group_names) if n in set(groups)]
    if not keep:
        raise ValueError(
            f"region_steering: none of {list(groups)} among qmap groups {fn.group_names}"
        )
    kept = torch.isin(fn.gid, torch.tensor(keep, device=fn.gid.device))
    scale = len(fn.group_names) / len(keep)
    fn.track_weight = torch.where(kept, fn.track_weight * scale, 0.0)
    return fn


class RegionSteering:
    """State and update of the steered class table (see the module docstring)."""

    def __init__(self, config: dict, lw, di: int, train_ds, steer_ds, loss_params: dict,
                 device, out_dir=None):
        self.cfg = SteeringConfig.from_dict(config)
        self.di = di
        self.lw = lw
        if lw.class_weights[di] is None or lw.track_groups[di] is None:
            raise ValueError("region_steering needs a per-group class table on its dataset")
        self.steer_ds = steer_ds
        check_valid_fold(steer_ds)
        self.device = device
        self.out_dir = out_dir
        self.counts = np.asarray(lw.class_bin_counts[di], dtype=float)
        self.group_tracks = np.asarray(lw.group_tracks[di], dtype=float)
        w = lw.class_weights[di]
        self.shape = tuple(w.shape)
        self.class_names = list(train_ds.class_map.class_names)
        self.group_names = list(train_ds.class_map.group_names)
        # cells with training bins and tracks
        n = loss_weights.cell_counts(self.counts, self.group_tracks)
        self.cells = [(c, g) for c in range(self.shape[0]) for g in range(self.shape[1])
                      if n[c, g] > 0]
        self.log_w = torch.log(w.detach().double().cpu())
        self.updates = 0
        self.calib = []  # centred-score RMS of the calibration updates
        self.sigma = None
        self.hg_steps = 0
        self.pass_ = 0
        self.pos = 0
        self._perm = None
        self.val_loss = metrics.PoissonTreeLoss(
            split_exp=loss_params.get("split_exp", 0),
            split_knee=loss_params.get("split_knee", 1),
            weight_range=loss_params.get("weight_range", 1),
            weight_exp=loss_params.get("weight_exp", 1),
            split_step=loss_params.get("split_step", 0),
        ).to(device)
        if loss_params.get("loss", "").lower() != "poisson_tree":
            raise ValueError("region_steering is written for the poisson_tree loss")
        # the training loss per (sequence, track), weighted as in training
        self.train_loss = trainer_parse_loss(loss_params)
        self.train_loss.reduction = "none"
        self.target_fn = self._build_target(train_ds, loss_params)

    # -- targets -------------------------------------------------------------------

    def _build_target(self, ds, p):
        fn, mods = build_target(self.cfg, ds, p, self.device, self.val_loss)
        for name, m in mods.items():
            setattr(self, name, m)
        return fn

    # -- validation batches ----------------------------------------------------------

    def _next_indices(self, n):
        out = []
        while len(out) < n:
            if self._perm is None:
                rng = np.random.default_rng([self.cfg.seed, 777, self.pass_])
                self._perm = rng.permutation(len(self.steer_ds))
            take = min(n - len(out), len(self._perm) - self.pos)
            out.extend(self._perm[self.pos:self.pos + take].tolist())
            self.pos += take
            if self.pos >= len(self._perm):
                self.pass_, self.pos, self._perm = self.pass_ + 1, 0, None
        return out

    def val_batch(self, batch_size):
        idx = self._next_indices(batch_size)
        return BatchData.collate([self.steer_ds[i] for i in idx]), idx

    # -- the update ------------------------------------------------------------------

    def due(self, di: int, global_step: int) -> bool:
        """Count a training step of dataset ``di``; True when an update is due (every
        ``every``-th step of the weighted dataset, from global step ``start_step``)."""
        if di != self.di:
            return False
        self.hg_steps += 1
        return global_step >= self.cfg.start_step and self.hg_steps % self.cfg.every == 0

    def update(self, module, x, y, labels, bin_w, sample_w, step: int, epoch: int):
        """One steering update on the training batch (x, y, labels); writes W."""
        t0 = time.time()
        model = module.model
        params = trunk_parameters(model)
        buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
        devices = [x.device] if x.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            v, u, cos_vu, val_idx = self._directions(module, params)
            scores, info = self._train_scores(
                module, params, x, y, labels, bin_w, sample_w, v, u
            )
        with torch.no_grad():
            for k, b in model.named_buffers():
                b.copy_(buffers[k])
        moved = self._apply(scores)
        if x.device.type == "cuda":
            torch.cuda.synchronize(x.device)
        info["seconds"] = time.time() - t0
        self._log(step, epoch, scores, info, cos_vu, moved, val_idx)
        return scores

    def _forward(self, module, x):
        with torch.autocast(device_type=x.device.type, dtype=module.mix_dtype):
            return model_coverage(module, x, self.di)

    def _directions(self, module, params):
        v = u = None
        val_idx = []
        for _ in range(self.cfg.val_batches):
            bd, idx = self.val_batch(module.batch_size)
            val_idx += idx
            xv = bd.sequence.to(self.device)
            yv = bd.coverage_targets.to(self.device).float()
            um = None if bd.unit_mask is None else bd.unit_mask.to(self.device)
            cov = self._forward(module, xv)
            lv = self.val_loss(cov, yv)
            if self.cfg.target == "tree":
                gu = flat_grad(lv, params, retain_graph=False)
                gv = gu
            else:
                gv = flat_grad(self.target_fn(cov, yv, um), params)
                gu = flat_grad(lv, params, retain_graph=False)
            v = gv if v is None else v + gv
            u = gu if u is None else u + gu
        cos_vu = cosine(v, u)
        v_raw = v
        if self.cfg.project_coverage and self.cfg.target != "tree":
            v = v - (v @ u) / (u @ u).clamp_min(1e-30) * u
        self._v_raw = v_raw
        return v, u, cos_vu, val_idx

    def _train_scores(self, module, params, x, y, labels, bin_w, sample_w, v, u):
        di = self.di
        with torch.autocast(device_type=x.device.type, dtype=module.mix_dtype):
            cov = model_coverage(module, x, di)
            per = self.train_loss(
                cov, y, None, bin_weights=bin_w, sample_weights=sample_w
            )  # B x T
            lw_loss = metrics.weighted_reduce(per, module.target_w[di], "mean")
            total = lw_loss
            if module.qmap_fns is not None and module.qmap_weight[di] > 0:
                # the eager module behind a torch.compile wrapper: compiled backward
                # graphs refuse retain_graph, which the cell gradients need
                qmap = getattr(module.qmap_fns[di], "_orig_mod", module.qmap_fns[di])
                total = total + module.qmap_weight[di] * qmap(cov, y)
        per_track = per.detach().float().sum(0)
        g_all = flat_grad(total, params)
        grads = class_gradients(
            cov, lw_loss, params, labels, self.lw.track_groups[di], self.cells
        )
        gg = (g_all @ g_all).clamp_min(1e-30)
        tg = self.lw.track_groups[di]
        loss_share = {
            g: float(per_track[tg == g].sum() / per_track.sum())
            for g in range(self.shape[1])
        }
        scores, info = {}, {}
        g_cov = None
        for cell, gc in grads.items():
            g_cov = gc.clone() if g_cov is None else g_cov + gc
            n = gc.norm()
            has = bool(cell_mask(labels, tg, *cell).any())
            s = cosine(gc, v) if has else float("nan")
            scores[cell] = s
            info[cell] = {
                "score_unprojected": cosine(gc, self._v_raw) if has else float("nan"),
                "score_valcov": cosine(gc, u) if has else float("nan"),
                "grad_norm": float(n),
                "grad_share": float(gc @ g_all / gg),
                "loss_share_group": loss_share[cell[1]],
            }
        info["qmap_share"] = float((g_all - g_cov) @ g_all / gg)
        info["sum_check"] = float((g_cov - flat_grad(lw_loss, params, retain_graph=False)).norm()
                                  / g_cov.norm().clamp_min(1e-30))
        return scores, info

    def _apply(self, scores) -> bool:
        cells = [c for c, s in scores.items() if math.isfinite(s)]
        if not cells:
            return False
        s = np.array([scores[c] for c in cells])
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
        w = loss_weights.project_weights_global(
            torch.exp(self.log_w).numpy(), self.counts, self.group_tracks,
            self.cfg.lo, self.cfg.hi,
        )
        self.log_w = torch.log(torch.from_numpy(w))
        with torch.no_grad():
            self.lw.class_weights[self.di].copy_(
                torch.from_numpy(w).to(self.lw.class_weights[self.di])
            )
        return True

    def _log(self, step, epoch, scores, info, cos_vu, moved, val_idx):
        if self.out_dir is None:
            return
        path = f"{self.out_dir}/steering.tsv"
        new = not os.path.exists(path)
        w = torch.exp(self.log_w).numpy()
        with open(path, "a") as f:
            if new:
                f.write("update\tstep\tepoch\tclass\tgroup\tweight\tscore\tscore_unprojected"
                        "\tscore_valcov\tgrad_norm\tgrad_share\tloss_share_group\tqmap_share"
                        "\tcos_target_valcov\tsigma\tmoved\tsum_check\tseconds\n")
            for (c, g), s in scores.items():
                i = info[(c, g)]
                f.write(
                    f"{self.updates}\t{step}\t{epoch}\t{self.class_names[c]}\t{self.group_names[g]}"
                    f"\t{w[c, g]:.6g}\t{s:.6g}\t{i['score_unprojected']:.6g}\t{i['score_valcov']:.6g}"
                    f"\t{i['grad_norm']:.6g}\t{i['grad_share']:.6g}\t{i['loss_share_group']:.6g}"
                    f"\t{info['qmap_share']:.6g}\t{cos_vu:.6g}"
                    f"\t{'' if self.sigma is None else f'{self.sigma:.6g}'}\t{int(moved)}"
                    f"\t{info['sum_check']:.3g}\t{info['seconds']:.3f}\n"
                )
        with open(f"{self.out_dir}/steering_val_windows.txt", "a") as f:
            f.write(f"{self.updates}\t{','.join(map(str, val_idx))}\n")

    # -- checkpoint state --------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "log_w": self.log_w.clone(),
            "updates": self.updates,
            "calib": list(self.calib),
            "sigma": self.sigma,
            "hg_steps": self.hg_steps,
            "pass": self.pass_,
            "pos": self.pos,
        }

    def load_state_dict(self, s: dict) -> None:
        self.log_w = s["log_w"].clone().double().cpu()
        self.updates, self.calib, self.sigma = s["updates"], list(s["calib"]), s["sigma"]
        self.hg_steps, self.pass_, self.pos = s["hg_steps"], s["pass"], s["pos"]
        self._perm = None
        with torch.no_grad():
            self.lw.class_weights[self.di].copy_(
                torch.exp(self.log_w).to(self.lw.class_weights[self.di])
            )


def build_target(cfg: SteeringConfig, ds, p: dict, device, tree_loss=None):
    """(target(yhat, y, unit_mask), {attribute: module}) for ``cfg.target`` on dataset
    ``ds`` (targets_df, target_hist, strand_pair, target_length) and the training
    params ``p``. ``tree_loss`` is the validation PoissonTreeLoss of the tree target.
    Shared by RegionSteering and per_bin_scoring."""
    t = cfg.target
    if t == "tree":
        if tree_loss is None:
            raise ValueError("build_target: the tree target needs tree_loss")
        return (lambda yh, y, unit_mask: tree_loss(yh, y)), {}
    if t == "qmap":
        fn = metrics.QmapCrossTrackLoss(
            ds.targets_df,
            ds.target_hist,
            p.get("weight_range", 1),
            p.get("weight_exp", 1),
            p.get("spec_group_min", 20),
            form="proj",
        ).to(device)
        fn = restrict_qmap(fn, cfg.rna_groups)
        return (lambda yh, y, unit_mask: fn(yh, y)), {"qmap_target": fn}
    dcfg = dict(cfg.deviation)
    groups = sample_groups(ds.targets_df, cfg.rna_assay, cfg.rna_groups, ds.strand_pair)
    pw = metrics.position_weights(
        ds.target_length, p.get("weight_range", 1), p.get("weight_exp", 1)
    )
    for key in ("threshold", "pseudocount", "denominators"):
        if key not in dcfg:
            raise ValueError(f"region_steering.deviation.{key} is required (calibrate offline)")
    fn = deviation_loss.DeviationLoss(
        groups,
        pw.flatten(),
        block_bins=int(dcfg.get("block_bins", 4)),
        pseudocount=dcfg["pseudocount"],
        threshold=dcfg["threshold"],
        denominators=dcfg["denominators"],
        space=dcfg.get("space", "untransformed"),
    ).to(device)
    return (lambda yh, y, unit_mask: fn(yh, y, unit_mask)), {"dev_target": fn}


def trainer_parse_loss(p: dict):
    """The training coverage loss as hound_train_pl builds it (science.build_loss_fn)."""
    from baskerville.lightning import science  # noqa: PLC0415

    return science.build_loss_fn(p)


def model_coverage(module, x, di):
    """Coverage predictions of the uncompiled model for dataset di's head."""
    yh = module.model(x, di, di=module.model_di)
    return yh.coverage


def check_valid_fold(ds) -> None:
    """The steering windows must be exactly the validation fold's zarr."""
    if ds.split_label != "valid":
        raise ValueError("region_steering: the steering dataset must be the valid split")
    if ds.fold is not None:
        n = len([f for f in os.listdir(os.path.join(ds.data_dir, "examples"))
                 if f.startswith("fold") and f.endswith(".zarr")])
        from baskerville.dataset import compute_fold_splits  # noqa: PLC0415

        s = compute_fold_splits(n, ds.fold, getattr(ds, "cross", 0))
        names = sorted(os.path.basename(z.rstrip("/")) for z in ds.zarr_files)
        if names != [f"fold{s['valid']}.zarr"] or s["valid"] == s["test"]:
            raise ValueError(
                f"region_steering: steering zarrs {names} are not the valid fold "
                f"fold{s['valid']}.zarr (test fold {s['test']})"
            )
