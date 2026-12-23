"""Pure functions for the training science, copied from ``trainer.Trainer`` methods.

Each function names the Trainer method it copies; ``tests/test_lightning_science.py``
asserts it gives what the Trainer path gives, so a later change to trainer.py
shows up as a failing test instead of silently changing the Lightning path.

Imported unchanged (stateless): ``metrics`` losses and metrics, ``loss_weights``
and ``deviation_loss`` helpers, ``trainer.parse_loss``, ``trainer.parse_target_weights``
and ``trainer.parse_stop_stat`` (module-level functions of their arguments only).
"""

from __future__ import annotations

import dataclasses
import json
import math
import re

import numpy as np
import pandas as pd
import torch
from schedulefree import AdamWScheduleFree
from torch.optim.lr_scheduler import LambdaLR, LinearLR, SequentialLR

from baskerville import deviation_loss, loss_weights, metrics, promoter_dropout
from baskerville.trainer import (
    WEIGHTED_LOSSES,
    parse_loss,
    parse_stop_stat,
    parse_target_weights,
    per_dataset,
)
from baskerville.types import BatchData, ModelOutput

__all__ = [
    "LossWeights",
    "PromoterDropoutLossMask",
    "parse_loss",
    "parse_stop_stat",
    "parse_target_weights",
]

# params["train"] keys v1 refuses (online reweighting, eQTL steering, other tasks)
UNSUPPORTED_LOSS_WEIGHT_KEYS = ("hook", "meta_valid")


def check_supported(params: dict) -> None:
    """Raise on training options outside v1's scope."""
    lw = params.get("loss_weights", {}) or {}
    for key in UNSUPPORTED_LOSS_WEIGHT_KEYS:
        if lw.get(key):
            raise ValueError(
                f"loss_weights.{key} (online reweighting) is not supported by "
                "hound_train_pl v1; use hound_train"
            )
    if params.get("loss", "poisson").lower() == "mlm":
        raise ValueError("the mlm loss is not supported by hound_train_pl v1")
    if params.get("mix_dtype") == "float16":
        raise ValueError("float16 (GradScaler) is not supported; use bfloat16")
    if params.get("seed") is None:
        raise ValueError(
            "hound_train_pl needs train.seed (data order and augmentation are seeded)"
        )


def parse_mix_dtype(value):
    """``params["mix_dtype"]`` -> torch dtype (copy of Trainer.__init__)."""
    if value is None:
        return torch.float32
    if value == "float16":
        return torch.float16
    if value == "bfloat16":
        return torch.bfloat16
    if isinstance(value, str):
        raise ValueError(f"Mixed precision dtype {value} not recognized")
    return value


def build_loss_fn(params: dict):
    """The coverage loss (copy of the Trainer.__init__ loss block)."""
    if params.get("split_step") and "total_weight" in params:
        raise ValueError("split_step sets the window-total weight; drop total_weight")
    return parse_loss(
        params.get("loss", "poisson").lower(),
        params.get("spec_weight", 1),
        params.get("total_weight", 1),
        params.get("weight_range", 1),
        params.get("weight_exp", 1),
        params.get("split_exp", 0),
        params.get("split_knee", 1),
        params.get("split_step", 0),
    )


def build_qmap_fns(params: dict, train_data, device):
    """(qmap_weight per dataset, QmapCrossTrackLoss per dataset or None) for the
    cross-track term (copy of the Trainer.__init__ qmap block)."""
    weights = per_dataset(params.get("qmap_weight", 0), len(train_data), "qmap_weight")
    if not any(w > 0 for w in weights):
        return weights, None
    fns = [
        metrics.QmapCrossTrackLoss(
            data.targets_df,
            data.target_hist,
            params.get("weight_range", 1),
            params.get("weight_exp", 1),
            params.get("spec_group_min", 20),
            form=params.get("qmap_form", "mse"),
        ).to(device)
        for data in train_data
    ]
    return weights, fns


def build_gene_loss_fn(params: dict):
    """The gene loss (copy of the Trainer.__init__ gene-loss block)."""
    label = params.get("loss_gene", "poisson").lower()
    if label == "poisson":
        return metrics.GenePoissonLoss()
    if label == "mse":
        return metrics.GeneMSELoss()
    raise ValueError(
        f"Gene loss function '{label}' not recognized. Use 'poisson' or 'mse'."
    )


def target_weights(train_data, rules, device, gene: bool = False):
    """Per-dataset (1, T) track loss weights, None where all are 1
    (copy of Trainer._setup_target_weights)."""
    head = "gene" if gene else "coverage"
    df_attr = "targets_gene_df" if gene else "targets_df"
    out = []
    for di, data in enumerate(train_data):
        targets_df = getattr(data, df_attr, None)
        weights = None
        if targets_df is not None and not targets_df.empty:
            weights = parse_target_weights(targets_df, rules)
        if weights is None or np.allclose(weights, 1):
            out.append(None)
            continue
        if not gene and not np.allclose(weights, weights[data.strand_pair]):
            raise ValueError(f"dataset {di} loss weights differ within a strand pair")
        values, counts = np.unique(weights, return_counts=True)
        print(f"-- dataset {di} {head} loss weights --")
        print("\n".join(f"{v:8.4f} x {c}" for v, c in zip(values, counts)))
        out.append(
            torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(0)
        )
    return out


@dataclasses.dataclass
class LossWeights:
    """Per-dataset class (bin) and sample weights (see Trainer._setup_loss_weights).

    ``class_weights[di]``: (num_classes, num_groups) tensor indexed by a batch's
    ``bin_labels`` and, per track, ``track_groups[di]`` (None if shared);
    ``sample_weights[di]``: indexed by ``seq_index``. None where unset."""

    class_weights: list
    sample_weights: list
    track_groups: list
    class_bin_counts: list

    @property
    def any(self) -> bool:
        return any(w is not None for w in self.class_weights + self.sample_weights)


def setup_loss_weights(train_data, config, loss: str, device, out_dir=None):
    """Class and sample weights normalized to mean 1 over training (copy of
    Trainer._setup_loss_weights without the hook). Writes class_weights_ds{di}.tsv
    to ``out_dir`` when given (rank 0)."""
    config = config or {}
    if config.get("hook"):
        raise ValueError("loss_weights.hook is not supported by hound_train_pl v1")
    lw_di = loss_weights.weighted_dataset(config, len(train_data))
    cws, sws, tgs, counts = [], [], [], []
    for di, ds in enumerate(train_data):
        cw = sw = tg = None
        if getattr(ds, "class_map", None) is not None:
            by_split = loss_weights.class_bin_counts_by_split(ds)
            loss_weights.check_class_coverage(ds, by_split)
            counts.append(by_split["train"])
            w = loss_weights.normalize_class_weights(
                ds.class_map.class_weights, by_split["train"]
            )
            if out_dir is not None:
                loss_weights.write_class_weights(
                    f"{out_dir}/class_weights_ds{di}.tsv", ds.class_map, w, by_split
                )
            cw = torch.tensor(w, dtype=torch.float32, device=device)
            if ds.class_map.shared:
                if config.get("group_by") or config.get("group_map"):
                    print("warning: group_by/group_map ignored for a shared table")
            else:
                groups = ds.class_map.track_groups(
                    ds.targets_df,
                    config.get("group_by", "assay"),
                    config.get("group_map"),
                    ds.strand_pair,
                )
                tg = torch.tensor(groups, device=device)
        if config.get("sample_weights") and di == lw_di:
            raw = loss_weights.read_sample_weights(
                config["sample_weights"], ds.seqs_bed
            )
            w = loss_weights.normalize_sample_weights(raw, ds.seq_indexes)
            sw = torch.tensor(w, dtype=torch.float32, device=device)
        cws.append(cw)
        sws.append(sw)
        tgs.append(tg)
    lw = LossWeights(cws, sws, tgs, counts)
    if lw.any and loss not in WEIGHTED_LOSSES:
        raise ValueError(f"loss weights need one of {WEIGHTED_LOSSES}, not {loss}")
    return lw


def setup_deviation_loss(params: dict, train_data, device, out_dir=None):
    """(dev_module or None, lambda) for ``params["deviation_loss"]`` (copy of
    Trainer._setup_deviation_loss without meta-validation). Writes
    deviation_loss_setup.json to ``out_dir`` when given (rank 0)."""
    config = params.get("deviation_loss", {}) or {}
    lam = float(config.get("lambda", 0.0))
    if lam == 0:
        return None, 0.0
    loss = params.get("loss", "poisson").lower()
    if loss != "poisson_mn" or len(train_data) != 1:
        raise ValueError("deviation loss needs poisson_mn and one train dataset")
    ds = train_data[0]
    if getattr(ds, "unit_map", None) is None:
        raise ValueError("deviation loss needs a train dataset with a unit map")
    cell_types = pd.read_csv(config["cell_types"], sep="\t")
    groups = deviation_loss.assay_groups(
        ds.targets_df,
        cell_types,
        config.get("assays", ["rna"]),
        ds.strand_pair,
        config.get("group_column", "cell_type_group"),
    )
    pw_loss = metrics.PoissonMultinomialLoss(
        weight_range=params.get("weight_range", 1),
        weight_exp=params.get("weight_exp", 1),
    )
    pw_loss._setup_position_weights(ds.target_length, "cpu")
    module = deviation_loss.DeviationLoss(
        groups,
        pw_loss.position_weights.flatten(),
        block_bins=int(config.get("block_bins", 4)),
        pseudocount=config.get("pseudocount", 0.1),
        threshold=config.get("threshold", 1.0),
        space=config.get("space", "untransformed"),
    ).to(device)
    denominators = config.get("denominators")
    estimated = denominators is None
    if estimated:
        n = int(config.get("denominator_windows", 512))
        print(
            f"deviation loss: estimating denominators from {n} training windows; "
            "put them in the config to skip this",
            flush=True,
        )
        denominators = deviation_loss.estimate_denominators(module, ds, n)
    module.denominators = deviation_loss.per_assay(
        denominators, len(groups), "denominator"
    )
    if out_dir is not None:
        with open(f"{out_dir}/deviation_loss_setup.json", "w") as f:
            json.dump(
                {
                    "lambda": lam,
                    "space": module.space,
                    "assays": [g.assay for g in groups],
                    "tracks": [len(g.tracks) for g in groups],
                    "samples": [g.sample_sums.shape[1] for g in groups],
                    "groups": [g.group_names for g in groups],
                    "pseudocounts": module.pseudocounts,
                    "thresholds": module.thresholds,
                    "denominators": module.denominators,
                    "denominators_estimated": estimated,
                },
                f,
                indent=2,
            )
    return module, lam


def batch_loss_weights(lw: LossWeights, di: int, batch: BatchData, device):
    """(bin_labels, bin_weights, sample_weights) on ``device``; None where unset
    (copy of Trainer._batch_loss_weights)."""
    labels = bin_w = sample_w = None
    if lw.class_weights[di] is not None:
        labels = batch.bin_labels.to(device, non_blocking=True).long()
        cw, tg = lw.class_weights[di], lw.track_groups[di]
        if tg is None:
            bin_w = cw[labels, 0]  # B x L, shared by tracks
        else:
            bin_w = cw[:, tg][labels].permute(0, 2, 1)  # B x T x L
    if lw.sample_weights[di] is not None:
        seq_index = batch.seq_index.to(device, non_blocking=True)
        sample_w = lw.sample_weights[di][seq_index]
    return labels, bin_w, sample_w


@dataclasses.dataclass
class PromoterDropoutLossMask:
    """Per-dataset assay-selective loss mask for promoter-dropped bins."""

    track_mask: list  # (T,) float32 tensor (1.0 = masked assay, 0.0 = kept), or None
    mask_qmap: bool = True

    @property
    def any(self) -> bool:
        return any(m is not None for m in self.track_mask)


def setup_promoter_dropout(train_data, config, loss: str, device, out_dir=None):
    """Build per-dataset assay masks for ``train.promoter_dropout``.

    Writes ``promoter_dropout_setup.json`` to ``out_dir`` when given (rank 0)
    and active. Returns ``PromoterDropoutLossMask``.
    """
    config = config or {}
    pd_di = promoter_dropout.dropout_dataset(config, len(train_data))
    mask_groups = config.get("mask_loss_groups", ["dnase", "atac", "chip", "cage"])
    group_by = config.get("group_by", "assay")
    mask_qmap = bool(config.get("mask_qmap", True))
    masks = [None] * len(train_data)
    if pd_di is None:
        return PromoterDropoutLossMask(masks, mask_qmap=mask_qmap)
    if loss not in WEIGHTED_LOSSES:
        raise ValueError(
            f"promoter_dropout loss masking needs one of {WEIGHTED_LOSSES}, not {loss}"
        )
    ds = train_data[pd_di]
    if getattr(ds, "promoter_dropout", None) is None:
        raise ValueError(
            f"promoter_dropout configured for dataset {pd_di} but train_data[{pd_di}] "
            "was built without promoter_dropout"
        )
    m_np = promoter_dropout.masked_track_mask(
        ds.targets_df, mask_groups, group_by=group_by, strand_pair=ds.strand_pair
    )
    if m_np.any():
        masks[pd_di] = torch.tensor(m_np, dtype=torch.float32, device=device)
    if out_dir is not None:
        pd_obj = ds.promoter_dropout
        with open(f"{out_dir}/promoter_dropout_setup.json", "w") as f:
            json.dump(
                {
                    "dataset": pd_di,
                    "tss_bed": pd_obj.tss_bed,
                    "num_intervals": pd_obj.num_intervals,
                    "p_gene": pd_obj.p_gene,
                    "radius_bp": pd_obj.radius_bp,
                    "fill": pd_obj.fill,
                    "seed": pd_obj.seed,
                    "group_by": group_by,
                    "mask_loss_groups": list(mask_groups),
                    "mask_qmap": mask_qmap,
                    "num_tracks_total": int(len(m_np)),
                    "num_tracks_masked": int((m_np > 0).sum()),
                    "num_tracks_unmasked": int((m_np == 0).sum()),
                },
                f,
                indent=2,
            )
    return PromoterDropoutLossMask(masks, mask_qmap=mask_qmap)


def apply_promoter_dropout_mask(
    pd_mask: PromoterDropoutLossMask, di: int, batch: BatchData, bin_w, device
):
    """Combine promoter-dropout bin mask with optional ``bin_w`` and return ``(bin_w, qmap_bin_w)``."""
    tm = pd_mask.track_mask[di]
    if tm is None or batch.prom_mask_bins is None:
        return bin_w, None
    pm = batch.prom_mask_bins.to(device, non_blocking=True).float()  # (B, L)
    # 0.0 on masked bins for masked assays, 1.0 everywhere else
    prom_w = 1.0 - pm.unsqueeze(1) * tm.view(1, -1, 1)  # (B, T, L)
    if bin_w is None:
        out_bin_w = prom_w
    elif bin_w.dim() == 2:
        out_bin_w = bin_w.unsqueeze(1) * prom_w
    else:
        out_bin_w = bin_w * prom_w
    qmap_bin_w = prom_w if pd_mask.mask_qmap else None
    return out_bin_w, qmap_bin_w


@dataclasses.dataclass
class LossTerms:
    """The total loss and, when the deviation loss is on, its parts (detached)."""

    loss: torch.Tensor
    cov_loss: torch.Tensor | None = None
    dev_loss: torch.Tensor | None = None


def compute_loss(
    yh: ModelOutput,
    y,
    yg,
    gene_presence,
    species_weight,
    *,
    loss_fn,
    target_weights_cov,
    loss_gene_fn=None,
    target_weights_gene=None,
    gene_weight: float = 1.0,
    bin_weights=None,
    sample_weights=None,
    qmap_fn=None,
    qmap_weight: float = 0.0,
    qmap_bin_weights=None,
    dev_module=None,
    dev_lambda: float = 0.0,
    unit_mask=None,
    device="cpu",
) -> LossTerms:
    """Combined coverage (+ lambda * L_dev) + gene loss (copy of
    Trainer._compute_loss; returns the deviation parts instead of accumulating them)."""
    loss = torch.tensor(0.0, device=device)
    terms = LossTerms(loss)
    if yh.has_coverage and y is not None:
        if bin_weights is None and sample_weights is None:
            cov_loss = loss_fn(yh.coverage, y, target_weights_cov)
        else:
            cov_loss = loss_fn(
                yh.coverage,
                y,
                target_weights_cov,
                bin_weights=bin_weights,
                sample_weights=sample_weights,
            )
        if qmap_fn is not None and qmap_weight > 0:
            if qmap_bin_weights is None:
                cov_loss = cov_loss + qmap_weight * qmap_fn(yh.coverage, y)
            else:
                cov_loss = cov_loss + qmap_weight * qmap_fn(
                    yh.coverage, y, bin_weights=qmap_bin_weights
                )
        loss = loss + cov_loss * species_weight
        if dev_module is not None and unit_mask is not None:
            dev = dev_module(yh.coverage, y, unit_mask)
            loss = loss + dev_lambda * dev * species_weight
            terms.cov_loss = cov_loss.detach()
            terms.dev_loss = dev.detach()
    if yh.has_gene and yg is not None:
        loss = (
            loss
            + loss_gene_fn(yh.gene, yg, gene_presence, target_weights_gene)
            * species_weight
            * gene_weight
        )
    terms.loss = loss
    return terms


def compute_stop_stat(results_list, stop_stat: dict, loss_fallback: bool) -> float:
    """Weighted sum of stop_stat metrics over datasets, higher is better (copy of
    Trainer._compute_stop_stat)."""
    stat = 0
    scored = []
    for results in results_list:
        if loss_fallback and results["r"] is None:
            stat -= results["loss"]
        else:
            scored.append(results)
    for key, weight in stop_stat.items():
        values = [res[key] for res in scored if res.get(key) is not None]
        if scored and not values:
            raise ValueError(f"stop_stat metric '{key}' absent from all datasets")
        stat += weight * sum(values)
    return stat


def weight_decay_groups(named_params, rules, default_weight_decay, verbose=True):
    """Parameter groups by the first matching weight-decay regex rule, then a default
    group (copy of Trainer._partition_weight_decay_groups)."""
    groups = [
        {
            "names": [],
            "params": [],
            "weight_decay": rule["weight_decay"],
            "lr_mult": rule.get("lr_mult", None),
            "regex": re.compile(rule["regex"]),
        }
        for rule in rules
    ] + [
        {
            "params": [],
            "names": [],
            "weight_decay": default_weight_decay,
            "lr_mult": None,
        }
    ]
    for name, param in named_params:
        match_i = -1
        for gi, group in enumerate(groups[:-1]):
            if "regex" in group and re.search(group["regex"], name):
                match_i = gi
                break
        groups[match_i]["names"].append(name)
        groups[match_i]["params"].append(param)
    for group in groups:
        group.pop("regex", None)
    if verbose:
        print("")
        for gi, group in enumerate(groups):
            print(f"-- parameter group {gi} --")
            print(f" => weight_decay = {group['weight_decay']}")
            if group.get("lr_mult") is not None:
                print(f" => lr_mult = {group['lr_mult']}")
            print("\n".join(group["names"]))
            if gi < len(groups) - 1:
                print("")
    caught = sum(len(g["params"]) for g in groups)
    if caught != len(named_params):
        print("[Warning] Not all named parameters caught in weight decay groups.")
    return groups


def learning_rates(params: dict):
    """(learning_rate, learning_rate_min) as in Trainer.__init__."""
    if "learning_rate_min" in params:
        return params["learning_rate_max"], params["learning_rate_min"]
    return params["learning_rate"], params["learning_rate"]


def make_optimizer(model: torch.nn.Module, params: dict):
    """The optimizer over ``model``'s named parameters (copy of Trainer._make_optimizer).
    Pass the uncompiled module so the regex rules see plain parameter names."""
    lr, _ = learning_rates(params)
    named = list(model.named_parameters())
    groups = weight_decay_groups(
        named,
        params.get("weight_decay_rules", [{"regex": "bias", "weight_decay": 0.0}]),
        params.get("weight_decay", 0.0),
    )
    for group in groups:
        if group["lr_mult"] is not None:
            group["lr"] = lr * group["lr_mult"]
    beta1 = params.get("beta1", 0.9)
    beta2 = params.get("beta2", 0.999)
    momentum = params.get("momentum", 0.9)
    name = params.get("optimizer", "adam")
    schedule = params.get("schedule", "constant")
    if name == "adam":
        method, kw = torch.optim.Adam, {"betas": (beta1, beta2)}
    elif name == "adamw":
        kw = {"betas": (beta1, beta2)}
        if schedule == "free":
            method = AdamWScheduleFree
            kw["warmup_steps"] = params.get("warmup_steps", 1)
        else:
            method = torch.optim.AdamW
    elif name == "sgd":
        method, kw = torch.optim.SGD, {"momentum": momentum}
    else:
        raise ValueError(f"Optimizer {name} not recognized")
    return method(groups, lr=lr, **kw)


def make_scheduler(optimizer, params: dict, steps_per_epoch: int):
    """The lr scheduler, None under the free schedule (copy of Trainer._make_scheduler;
    Trainer's free-schedule placeholder is a constant-1 LambdaLR, i.e. a no-op)."""
    schedule = params.get("schedule", "constant")
    if schedule == "free":
        return None
    warmup_steps = params.get("warmup_steps", 1)
    warmup = LinearLR(
        optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps
    )
    if schedule == "constant":
        return warmup
    if schedule == "cosine":
        lr, lr_min = learning_rates(params)
        max_steps = params.get("train_epochs_max", 10000) * steps_per_epoch
        decay_steps = max_steps - warmup_steps
        min_factor = lr_min / lr

        def cosine_factor(step):
            return (
                min_factor
                + (1 - min_factor) * (1 + math.cos(math.pi * step / decay_steps)) / 2
            )

        cosine = LambdaLR(optimizer, lr_lambda=cosine_factor)
        return SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
        )
    raise ValueError(f"Scheduler {schedule} not recognized")


def module_has_running_stats(module) -> bool:
    """True if any submodule caches BatchNorm-style running statistics
    (copy of trainer._module_has_running_stats)."""
    return any(
        getattr(m, "track_running_stats", False)
        and getattr(m, "running_mean", None) is not None
        for m in module.modules()
    )


def collate_multi(batch):
    """(dataset_idx tensor, BatchData) for MultiDataset items (copy of
    Trainer._collate_multi)."""
    return torch.tensor([item[0] for item in batch]), BatchData.collate(
        [item[1] for item in batch]
    )


def unpack_batch(batch: BatchData, device):
    """(x, y, yg, gene_presence, gene_out_mask) on ``device``, y and yg as float
    (copy of Trainer._unpack_batch for BatchData)."""
    x = batch.sequence.to(device, non_blocking=True)
    y = batch.coverage_targets
    if y is not None:
        y = y.to(device, non_blocking=True).float()
    yg = gene_presence = gene_out_mask = None
    if batch.has_gene:
        yg = batch.gene_targets.to(device, non_blocking=True).float()
        gene_presence = batch.gene_presence.to(device, non_blocking=True)
        gene_out_mask = batch.gene_out_mask.to(device, non_blocking=True)
    return x, y, yg, gene_presence, gene_out_mask
