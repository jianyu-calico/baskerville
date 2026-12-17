"""SeqNN training as a LightningModule (manual optimization).

Per step (as Trainer._train_epoch_batches / _train_batch_cov / _optimizer_step):
zero_grad -> bf16-autocast forward + loss -> train metrics -> backward -> global
clip_grad_norm over the model's parameters -> optimizer (+ scheduler) step.

Per epoch end (as Trainer.fit): schedule-free eval point + BatchNorm re-estimation
(_eval_prep), validation on unpadded shards with metric states reduced over ranks,
log.txt / metrics.tsv in baskerville's format, best-model selection by stop_stat
with patience, model_best*.pth in baskerville's format, the resume checkpoint.
Validation runs here rather than in Lightning's validation loop: the forwards use
the unwrapped model, so uneven shards cause no DDP collective mismatch.
"""

from __future__ import annotations

import datetime
import functools
import gc
import json
import math
import os
import random
import re
import time

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist

from baskerville import dataset, eqtl_aux as eqtl_aux_mod, metrics
from baskerville.lightning import science
from baskerville.lightning.data import GlobalBatchSampler, ShardedEvalSampler
from baskerville.types import BatchData



def blosc_worker_init(nthreads: int, _worker_id: int) -> None:
    """DataLoader worker init: let blosc decode with ``nthreads`` threads. numcodecs'
    default (use_threads None) uses blosc threads only on the main thread, and zarr 3
    decodes in a worker thread (asyncio.to_thread), so decoding is single-threaded
    without this (analysis 2026-12-07_cerberus-data-io, step 1)."""
    import numcodecs.blosc

    numcodecs.blosc.use_threads = True
    numcodecs.blosc.set_nthreads(nthreads)

class SimulatedInterrupt(RuntimeError):
    """Raised by the BASKERVILLE_PL_TEST_STOP_AFTER_SAVES test hook."""


def _dist() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if _dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def sync_dataset_metrics(dm: metrics.DatasetMetrics, device) -> None:
    """Sum a DatasetMetrics' non-torchmetrics states over ranks, in place: the loss
    sum / count and the spec moment sums. (The torchmetrics r, r2 and gene metrics
    gather their own states in compute().) Call on every rank before compute()."""
    if not _dist():
        return
    t = torch.tensor([dm.loss._sum, dm.loss._count], dtype=torch.float64, device=device)
    _all_reduce_sum(t)
    dm.loss._sum, dm.loss._count = float(t[0]), float(t[1])
    spec = dm.spec
    if spec is not None and spec.enabled:
        for g in spec.groups:
            _all_reduce_sum(spec.track_sums[g])
            _all_reduce_sum(spec.mean_sums[g])
            c = torch.tensor([spec.count[g]], dtype=torch.float64, device=device)
            spec.count[g] = int(_all_reduce_sum(c).item())


def pending_state_path(out_dir: str, rank: int) -> str:
    return f"{out_dir}/last.rank{rank}.pending.pt"


def rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def truncate_epoch_log(path: str, limit: int) -> None:
    """Keep only the blocks of log.txt for epochs < limit (a block is an "Epoch k - ..."
    header and the lines after it): a pod killed after an epoch's log lines but before
    its checkpoint reruns that epoch and would log it twice."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.readlines()
    keep = []
    for line in lines:
        m = re.match(r"Epoch (\d+) - ", line)
        if m and int(m.group(1)) >= limit:
            break
        keep.append(line)
    if len(keep) < len(lines):
        with open(path, "w") as f:
            f.writelines(keep)


def truncate_logs(out_dir: str, limit: int) -> None:
    """Drop what was logged for epochs >= limit (log.txt, metrics.tsv, deviation_loss.tsv, eqtl_aux.tsv)."""
    truncate_epoch_log(f"{out_dir}/log.txt", limit)
    truncate_log(f"{out_dir}/metrics.tsv", "epoch", limit)
    truncate_log(f"{out_dir}/deviation_loss.tsv", "epoch", limit)
    truncate_log(f"{out_dir}/eqtl_aux.tsv", "epoch", limit)


def truncate_log(path: str, column: str, limit: int) -> None:
    """Keep only rows of the TSV ``path`` with ``column`` < limit (as
    Trainer._truncate_log)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.readlines()
    if not lines:
        return
    col = lines[0].rstrip("\n").split("\t").index(column)
    keep = [lines[0]] + [
        line for line in lines[1:] if float(line.split("\t")[col]) < limit
    ]
    with open(path, "w") as f:
        f.writelines(keep)


class SeqNNModule(pl.LightningModule):
    def __init__(
        self,
        params: dict,
        seqnn_model,
        train_data: list,
        eval_data: list,
        out_dir: str,
        allow_world_size_change: bool = False,
    ):
        super().__init__()
        science.check_supported(params)
        self.automatic_optimization = False
        self.p = params
        self.seqnn_model = seqnn_model
        self.model = seqnn_model.model
        self.train_data = train_data
        self.eval_data = eval_data
        self.out_dir = out_dir
        self.allow_world_size_change = allow_world_size_change
        self.num_datasets = len(train_data)

        p = params
        self.seed = int(p["seed"])
        self.batch_size = p["batch_size"]
        self.num_workers = p.get("num_workers", 0)
        self.num_eval_workers = p.get("num_eval_workers", None)
        if self.num_eval_workers is None:
            self.num_eval_workers = self.num_workers
        self.upsampling_rates = p.get("upsampling_rates", None)
        self.model_di = p.get("model_di", None)
        self.mix_dtype = science.parse_mix_dtype(p.get("mix_dtype", torch.float32))
        self.global_clipnorm = p.get("global_clipnorm", 1000.0)
        self.schedule = p.get("schedule", "constant")
        self.eval_prep_batches = p.get("eval_prep_batches", 50)
        self.train_epochs_min = p.get("train_epochs_min", 1)
        self.train_epochs_max = p.get("train_epochs_max", 10000)
        self.patience = p.get("patience", self.train_epochs_max)
        self.reset_unimproved = p.get("reset_unimproved", False)
        stop_stat = p.get("stop_stat", "weighted_r_r2")
        self.stop_stat = science.parse_stop_stat(stop_stat)
        self.stop_stat_loss_fallback = isinstance(stop_stat, str)
        self.spec_group_min = p.get("spec_group_min", 20)
        self.train_metrics_every = p.get("train_metrics_every", 10)
        self.species_weights = p.get("species_weights", [1] * self.num_datasets)
        self.gene_weight = p.get("gene_weight", 1)
        self.early_stop_datasets = p.get("early_stop_datasets", len(eval_data))
        self.full_validation_epoch_rate = p.get("full_validation_epoch_rate", 1)
        self.save_best_max = p.get("save_best_max", 5)
        self.save_check_after_epoch = p.get("save_check_after_epoch", 20)
        self.save_check_epoch_rate = p.get("save_check_epoch_rate", None)
        self.save_check_after_epoch2 = p.get("save_check_after_epoch2", None)
        self.save_check_epoch_rate2 = p.get("save_check_epoch_rate2", None)
        self.checkpoint_every_steps = p.get("checkpoint_every_steps", None)

        self.loss_label = p.get("loss", "poisson").lower()
        self.has_running_stats = science.module_has_running_stats(self.model)
        # Kept out of the module tree (no state_dict entries, no device moves by
        # Lightning): the loss modules register buffers lazily, and the compiled
        # handle would duplicate the model's parameters under "_orig_mod."
        loss_fn = science.build_loss_fn(p)
        train_model = self.model
        if p.get("compile", False):
            train_model = torch.compile(self.model)
            loss_fn = torch.compile(loss_fn, dynamic=False)
        self.__dict__["loss_fn"] = loss_fn
        self.__dict__["loss_gene_fn"] = science.build_gene_loss_fn(p)
        self.__dict__["train_model"] = train_model
        self.__dict__["dev_module"] = None
        self.__dict__["qmap_fns"] = None  # built in setup() on the device
        self.__dict__["eqtl_aux"] = None  # built in setup() on the device
        self.qmap_weight = [0] * self.num_datasets

        # training state saved in the resume checkpoint
        self.valid_best = -np.inf
        self.unimproved = 0
        self.saved_best_files: list[str] = []
        self.loss_nan = False
        self.last_epoch = -1
        self._epoch_step = 0
        self._global_step = 0
        self._start_epoch = 0
        self._epoch_done = True
        self._dataset_batches = [0] * self.num_datasets
        self._dev_sums = [0.0, 0.0, 0]
        self._eqtl_epoch_sums = [0.0, 0.0, 0.0, 0.0, 0, 0]
        self._pending = None  # mid-epoch resume: (epoch, position, batches, dev sums, eqtl sums)

    # -- setup ---------------------------------------------------------------------

    def setup(self, stage: str) -> None:
        device = self.trainer.strategy.root_device
        self.dev_type = device.type
        rank0 = self.trainer.is_global_zero
        out = self.out_dir if rank0 else None
        p = self.p
        self.target_w = science.target_weights(
            self.train_data, p.get("loss_weight", []), device
        )
        self.gene_target_w = science.target_weights(
            self.train_data, p.get("loss_weight_gene", []), device, gene=True
        )
        self.lw = science.setup_loss_weights(
            self.train_data, p.get("loss_weights"), self.loss_label, device, out
        )
        dev_module, self.dev_lambda = science.setup_deviation_loss(
            p, self.train_data, device, out
        )
        self.__dict__["dev_module"] = dev_module
        self.qmap_weight, qmap_fns = science.build_qmap_fns(p, self.train_data, device)
        if qmap_fns is not None and p.get("compile", False):
            qmap_fns = [torch.compile(fn, dynamic=False) for fn in qmap_fns]
        self.__dict__["qmap_fns"] = qmap_fns
        aux_cfg = p.get("eqtl_aux")
        if aux_cfg and aux_cfg.get("enabled", True):
            if self.trainer.world_size > 1:
                raise ValueError(
                    "eqtl_aux currently supports single-device (--devices 1) runs only"
                )
            aux_di = int(aux_cfg.get("dataset", 0))
            if not (0 <= aux_di < len(self.train_data)) or aux_di >= len(self.eval_data):
                raise ValueError(f"eqtl_aux.dataset={aux_di} out of range")
            aux_obj = eqtl_aux_mod.EqtlAuxObjective(
                self.train_data[aux_di],
                self.eval_data[aux_di],
                aux_cfg,
                device=device,
            )
            self.__dict__["eqtl_aux"] = aux_obj
            if out is not None:
                with open(f"{out}/eqtl_aux_setup.json", "w") as f:
                    json.dump(
                        {
                            "config": aux_cfg,
                            "train_splits": aux_obj.train_splits,
                            "valid_splits": aux_obj.valid_splits,
                            "forbidden_splits": sorted(aux_obj.forbidden_splits),
                            "train_counts": aux_obj.train_counts,
                            "valid_counts": aux_obj.valid_counts,
                            "train_eval_units": len(aux_obj.train_eval_units),
                            "train_eval_pairs": sum(
                                len(u.pairs) for u in aux_obj.train_eval_units
                            ),
                        },
                        f,
                        indent=2,
                    )
        self._init_metrics(device)
        world = self.trainer.world_size
        for di, ed in enumerate(self.eval_data):
            if len(ed) < world:
                # an empty shard would desynchronize the metric reductions
                raise ValueError(
                    f"eval dataset {di} has {len(ed)} windows, fewer than the "
                    f"{world} ranks"
                )
        self._eval_loaders = [self._eval_loader(ed) for ed in self.eval_data]
        if rank0:
            self.saved_best_files = sorted(
                [
                    f
                    for f in os.listdir(self.out_dir)
                    if re.match(r"model_best\d+\.pth$", f)
                ],
                key=lambda f: int(re.search(r"(\d+)", f).group(1)),
            )
        # model init used the same seed on every rank; dropout masks should differ
        if self.global_rank > 0:
            torch.manual_seed(self.seed * 1000 + self.global_rank)

    def _init_metrics(self, device):
        """Copy of Trainer._init_metrics (coverage task)."""
        model_head_cov = getattr(self.model, "heads_cov", None) is not None
        model_head_gene = getattr(self.model, "heads_gene", None) is not None
        self.train_metrics, self.valid_metrics = [], []
        for di in range(self.num_datasets):
            ds = self.train_data[di]
            has_coverage = ds.has_coverage and model_head_cov
            has_gene = ds.has_genes and model_head_gene
            num_targets = ds.num_targets if has_coverage else None
            num_gene_targets = ds.num_gene_targets if has_gene else None
            tm = metrics.DatasetMetrics(
                has_coverage,
                has_gene,
                num_targets,
                num_gene_targets,
                device,
                targets_df=getattr(ds, "targets_df", None),
                target_hist=getattr(ds, "target_hist", None),
                spec_group_min=self.spec_group_min,
            )
            self.train_metrics.append(tm)
            self.valid_metrics.append(
                metrics.DatasetMetrics(
                    has_coverage,
                    has_gene,
                    num_targets,
                    num_gene_targets,
                    device,
                    targets_df=getattr(ds, "targets_df", None),
                    spec_group_min=self.spec_group_min,
                    spec_like=tm.spec,
                )
            )
        stop_metrics = (
            self.valid_metrics[: min(self.early_stop_datasets, len(self.eval_data))]
            if self.eval_data
            else self.train_metrics
        )
        spec_keys = set()
        for m in stop_metrics:
            if m.spec is not None and m.spec.enabled and m.spec.groups:
                spec_keys.add("spec")
                spec_keys.update(f"spec/{g}" for g in m.spec.groups)
        for key in self.stop_stat:
            if (key == "spec" or key.startswith("spec/")) and key not in spec_keys:
                raise ValueError(f"stop_stat metric '{key}' absent from all datasets")

    def _pin(self) -> bool:
        return self.dev_type == "cuda" and self.p.get("pin_mem", True)

    def _eval_loader(self, ed):
        return torch.utils.data.DataLoader(
            ed,
            sampler=ShardedEvalSampler(
                len(ed), self.trainer.world_size, self.global_rank
            ),
            batch_size=self.batch_size,
            num_workers=self.num_eval_workers,
            drop_last=False,
            pin_memory=self._pin(),
            persistent_workers=False,
            collate_fn=BatchData.collate,
            generator=torch.Generator(),
            **self._worker_init(self.num_eval_workers),
        )

    def _worker_init(self, workers: int) -> dict:
        """DataLoader kwargs for train.blosc_threads (default unset: numcodecs as is)."""
        n = self.p.get("blosc_threads")
        if not n or workers == 0:
            return {}
        return {"worker_init_fn": functools.partial(blosc_worker_init, int(n))}

    def train_dataloader(self):
        multi = dataset.MultiDataset(self.train_data)
        self.train_sampler = GlobalBatchSampler(
            multi,
            self.batch_size,
            self.seed,
            world_size=self.trainer.world_size,
            rank=self.global_rank,
            upsampling_rates=self.upsampling_rates,
            mode="train",
        )
        self.train_sampler.set_epoch(getattr(self, "_start_epoch", 0))
        if self._pending is not None:
            self.train_sampler.resume(self._pending[0], self._pending[1])
        persistent = self.p.get("persistent_workers", True) and self.num_workers > 0
        # train.loader_in_order false: workers hand over batches as they finish instead of
        # in sampler order. A slow window then no longer stalls the queue (~1.4x loader
        # throughput on full Cerberus, analysis 2026-12-07_cerberus-data-io), but the batch
        # order depends on timing: each epoch still sees every batch once, a resumed run
        # sees the same remaining batches, and neither run's order is reproducible.
        in_order = bool(self.p.get("loader_in_order", True))
        extra = {"in_order": False} if (not in_order and self.num_workers > 0) else {}
        extra.update(self._worker_init(self.num_workers))
        # own generator: creating iterators must not draw from the global RNG
        self._train_loader = torch.utils.data.DataLoader(
            multi,
            batch_sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=self._pin(),
            persistent_workers=persistent,
            collate_fn=science.collate_multi,
            generator=torch.Generator(),
            **extra,
        )
        return self._train_loader

    def configure_optimizers(self):
        optimizer = science.make_optimizer(self.model, self.p)
        steps = self.p.get("train_batches_max")
        if steps is None:
            gb = self.batch_size * self.trainer.world_size
            rates = self.upsampling_rates or [1] * self.num_datasets
            steps = sum((len(ds) // gb) * r for ds, r in zip(self.train_data, rates))
        scheduler = science.make_scheduler(optimizer, self.p, steps)
        if scheduler is None:
            return optimizer
        # registered so Lightning checkpoints it; stepped here (manual optimization)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    @property
    def scheduler(self):
        if self.schedule == "free":
            return None
        return self.lr_schedulers()

    def _raw_optimizer(self):
        opt = self.optimizers()
        return getattr(opt, "optimizer", opt)

    # -- training --------------------------------------------------------------------

    def on_train_epoch_start(self) -> None:
        self.model.train()
        if self.schedule == "free":
            self._raw_optimizer().train()
        self._t0 = time.time()
        self._epoch_done = False
        if self._pending is not None and self._pending[0] == self.current_epoch:
            (
                _,
                self._epoch_step,
                self._dataset_batches,
                self._dev_sums,
                self._eqtl_epoch_sums,
            ) = self._pending
        else:
            self._epoch_step = 0
            self._dataset_batches = [0] * self.num_datasets
            self._dev_sums = [0.0, 0.0, 0]
            self._eqtl_epoch_sums = [0.0, 0.0, 0.0, 0.0, 0, 0]
        self._pending = None

    def training_step(self, batch, batch_idx):
        di_tensor, bd = batch
        di = int(di_tensor[0])
        device = self.device
        x, y, yg, gene_presence, gene_out_mask = science.unpack_batch(bd, device)
        sw = torch.tensor(self.species_weights[di]).to(
            device=device, dtype=torch.float32
        )
        _, bin_w, sample_w = science.batch_loss_weights(self.lw, di, bd, device)
        unit_mask = None
        if self.dev_module is not None and bd.unit_mask is not None:
            unit_mask = bd.unit_mask.to(device, non_blocking=True)

        opt = self.optimizers()
        opt.zero_grad()
        if self.eqtl_aux is not None and self.eqtl_aux.should_step(di):
            aux_st = self.eqtl_aux.backward_step(
                self.model, model_di=self.model_di
            )
            gn = (
                eqtl_aux_mod.trunk_grad_norm(self.model)
                if self.eqtl_aux.lam > 0.0
                else 0.0
            )
            n_p = aux_st["n_pairs"]
            self._eqtl_epoch_sums[0] += aux_st["l_margin"] * n_p
            self._eqtl_epoch_sums[1] += aux_st["sign_agree"] * n_p
            self._eqtl_epoch_sums[2] += aux_st["active_frac"] * n_p
            self._eqtl_epoch_sums[3] += gn
            self._eqtl_epoch_sums[4] += n_p
            self._eqtl_epoch_sums[5] += 1
        with torch.autocast(device_type=self.dev_type, dtype=self.mix_dtype):
            yh = self.train_model(
                x,
                di,
                di=self.model_di,
                gene_out_mask=gene_out_mask,
                gene_presence=gene_presence,
            )
            terms = science.compute_loss(
                yh,
                y,
                yg,
                gene_presence,
                sw,
                loss_fn=self.loss_fn,
                target_weights_cov=self.target_w[di],
                loss_gene_fn=self.loss_gene_fn,
                target_weights_gene=self.gene_target_w[di],
                gene_weight=self.gene_weight,
                bin_weights=bin_w,
                sample_weights=sample_w,
                qmap_fn=None if self.qmap_fns is None else self.qmap_fns[di],
                qmap_weight=self.qmap_weight[di],
                dev_module=self.dev_module,
                dev_lambda=self.dev_lambda,
                unit_mask=unit_mask,
                device=device,
            )
        loss = terms.loss
        if terms.dev_loss is not None:
            self._dev_sums[0] = self._dev_sums[0] + terms.cov_loss
            self._dev_sums[1] = self._dev_sums[1] + terms.dev_loss
            self._dev_sums[2] += 1

        score = self._dataset_batches[di] % self.train_metrics_every == 0
        self._dataset_batches[di] += 1
        self.train_metrics[di].update(
            yh, y if score else None, yg, gene_presence, loss, x.shape[0]
        )

        self.manual_backward(loss)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=self.global_clipnorm
        )
        opt.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self._epoch_step += 1
        self._global_step += 1
        self.log("train_loss", loss.detach(), on_step=True, prog_bar=True, logger=True)
        return loss.detach()

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        n = self.checkpoint_every_steps
        if n and self._global_step % n == 0:
            self.save_resume_checkpoint()

    # -- epoch end: eval point, validation, logging, best model, checkpoint ---------

    def _eval_prep(self) -> None:
        """Before validation: the schedule-free eval point and BatchNorm running stats
        re-estimated there (as Trainer._eval_prep; each rank uses its own first
        batches of the epoch); then, under DDP, the running stats averaged over ranks.

        DDP runs with broadcast_buffers=False, so each rank tracks its own running
        stats during training (saved per rank for exact resume); averaging them here,
        for every schedule, gives all ranks and model_best*.pth the same stats."""
        if self.schedule == "free":
            self._raw_optimizer().eval()
            if self.has_running_stats:
                steps = min(
                    self.eval_prep_batches * self.num_datasets, len(self._train_loader)
                )
                # the epoch's first batches, also after a mid-epoch resume
                self.train_sampler.clear_resume()
                with torch.no_grad():
                    it = iter(self._train_loader)
                    for _ in range(steps):
                        di_tensor, bd = next(it)
                        di = int(di_tensor[0])
                        x, _, _, gene_presence, gene_out_mask = science.unpack_batch(
                            bd, self.device
                        )
                        with torch.autocast(
                            device_type=self.dev_type, dtype=self.mix_dtype
                        ):
                            self.model(
                                x,
                                di,
                                di=self.model_di,
                                gene_out_mask=gene_out_mask,
                                gene_presence=gene_presence,
                            )
        if _dist() and self.has_running_stats:
            w = dist.get_world_size()
            with torch.no_grad():
                for m in self.model.modules():
                    if (
                        getattr(m, "track_running_stats", False)
                        and getattr(m, "running_mean", None) is not None
                    ):
                        _all_reduce_sum(m.running_mean).div_(w)
                        _all_reduce_sum(m.running_var).div_(w)
        if self.dev_type == "cuda":
            torch.cuda.empty_cache()

    def _validate(self, ei: int) -> int:
        """Validation over (a subset of) the eval datasets (as Trainer._validate_cov)."""
        n_eval = self.early_stop_datasets
        if ei % self.full_validation_epoch_rate == 0:
            n_eval = len(self._eval_loaders)
        for di in range(n_eval):
            for bd in self._eval_loaders[di]:
                x, y, yg, gene_presence, gene_out_mask = science.unpack_batch(
                    bd, self.device
                )
                sw = torch.tensor(self.species_weights[di]).to(
                    device=self.device, dtype=torch.float32
                )
                with torch.autocast(device_type=self.dev_type, dtype=self.mix_dtype):
                    yh = self.model(
                        x,
                        di,
                        di=self.model_di,
                        gene_out_mask=gene_out_mask,
                        gene_presence=gene_presence,
                    )
                    loss = science.compute_loss(
                        yh,
                        y,
                        yg,
                        gene_presence,
                        sw,
                        loss_fn=self.loss_fn,
                        target_weights_cov=self.target_w[di],
                        loss_gene_fn=self.loss_gene_fn,
                        target_weights_gene=self.gene_target_w[di],
                        gene_weight=self.gene_weight,
                        qmap_fn=None if self.qmap_fns is None else self.qmap_fns[di],
                        qmap_weight=self.qmap_weight[di],
                        device=self.device,
                    ).loss
                self.valid_metrics[di].update(
                    yh, y, yg, gene_presence, loss, x.shape[0]
                )
            if self.dev_type == "cuda":
                torch.cuda.empty_cache()
        return n_eval

    def on_train_epoch_end(self) -> None:
        ei = self.current_epoch
        rank0 = self.trainer.is_global_zero
        self._eval_prep()
        self.model.eval()
        with torch.no_grad():
            n_eval = self._validate(ei)
        eqtl_eval = None
        if self.eqtl_aux is not None:
            tr_eqtl, va_eqtl = self.eqtl_aux.evaluate_train_and_valid(
                self.model, model_di=self.model_di
            )
            eqtl_improved = va_eqtl["l_margin"] < self.eqtl_aux.best_valid_l_margin
            if eqtl_improved:
                self.eqtl_aux.best_valid_l_margin = va_eqtl["l_margin"]
                self.eqtl_aux.best_valid_epoch = ei
                if rank0:
                    self._atomic_save_state(f"{self.out_dir}/model_best_eqtl.pth")
                    with open(f"{self.out_dir}/eqtl_aux_best.json", "w") as f:
                        json.dump(
                            {
                                "epoch": ei,
                                "valid_l_margin": va_eqtl["l_margin"],
                                "valid_sign_agree": va_eqtl["sign_agree"],
                                "valid_spearman": va_eqtl["spearman"],
                                "train_eval_l_margin": tr_eqtl["l_margin"],
                                "train_eval_sign_agree": tr_eqtl["sign_agree"],
                                "train_eval_spearman": tr_eqtl["spearman"],
                            },
                            f,
                            indent=2,
                        )
            eqtl_eval = (tr_eqtl, va_eqtl, eqtl_improved)
        gc.collect()

        # metrics (computed on every rank: their states are reduced over ranks)
        lines, table_rows, stop_results = [], [], []
        for di in range(self.num_datasets):
            sync_dataset_metrics(self.train_metrics[di], self.device)
            train_results = self.train_metrics[di].compute()
            parts = [
                f"\n  Data {di}",
                self.train_metrics[di].format_log("train", train_results),
            ]
            self.loss_nan |= math.isnan(train_results["loss"])
            split_results = [("train", train_results)]
            if self.eval_data and di < n_eval:
                sync_dataset_metrics(self.valid_metrics[di], self.device)
                valid_results = self.valid_metrics[di].compute()
                parts.append(self.valid_metrics[di].format_log("valid", valid_results))
                if di < self.early_stop_datasets:
                    stop_results.append(valid_results)
                self.loss_nan |= math.isnan(valid_results["loss"])
                split_results.append(("valid", valid_results))
            elif not self.eval_data:
                stop_results.append(train_results)
            lines.append(" - ".join(parts[:1]) + " - " + " - ".join(parts[1:]))
            for split, results in split_results:
                for key, value in results.items():
                    if value is not None:
                        metric, _, group = key.partition("/")
                        table_rows.append(
                            f"{ei}\t{split}\t{di}\t{group or 'all'}\t{metric}\t{value:.6g}\n"
                        )
        stat = science.compute_stop_stat(
            stop_results, self.stop_stat, self.stop_stat_loss_fallback
        )
        # one decision for all ranks
        stat, loss_nan = self.trainer.strategy.broadcast((stat, self.loss_nan), src=0)
        self.loss_nan = loss_nan

        dev_row = None
        if self.dev_module is not None:
            sums = torch.tensor(
                [float(self._dev_sums[0]), float(self._dev_sums[1]), self._dev_sums[2]],
                dtype=torch.float64,
                device=self.device,
            )
            _all_reduce_sum(sums)
            cov, dev, n = float(sums[0]), float(sums[1]), int(sums[2])
            if n:
                share = self.dev_lambda * dev / (cov + self.dev_lambda * dev)
                dev_row = f"{ei}\t{cov / n:.6g}\t{dev / n:.6g}\t{self.dev_lambda}\t{share:.4f}\n"

        improved = stat > self.valid_best or not os.path.exists(
            f"{self.out_dir}/model_best.pth"
        )
        improved = self.trainer.strategy.broadcast(improved, src=0)
        if rank0:
            self._write_epoch(ei, lines, table_rows, dev_row, improved)
            if eqtl_eval is not None:
                self._write_eqtl_aux(ei, eqtl_eval[0], eqtl_eval[1], eqtl_eval[2])
        if improved:
            self.unimproved = 0
            self.valid_best = stat
        else:
            self.unimproved += 1
        if rank0:
            self._save_snapshots(ei, improved)

        for m in self.train_metrics + self.valid_metrics:
            m.reset()
        self.last_epoch = ei
        self._epoch_done = True
        # the next epoch's order (set here: Lightning calls set_epoch only on a
        # batch sampler's inner sampler, and after creating some iterators)
        self.train_sampler.set_epoch(ei + 1)
        if not self.loss_nan:
            self.save_resume_checkpoint()
            if rank0:
                with open(f"{self.out_dir}/progress.json", "w") as f:
                    json.dump(
                        {"epoch": ei + 1, "valid_best": float(self.valid_best)}, f
                    )
        if self.loss_nan or (
            ei + 1 >= self.train_epochs_min and self.unimproved > self.patience
        ):
            self.trainer.should_stop = True

    def _write_epoch(self, ei, lines, table_rows, dev_row, improved) -> None:
        epoch_time = time.time() - self._t0
        format_time = str(datetime.timedelta(seconds=epoch_time)).split(".")[0]
        header = f"Epoch {ei} - {format_time}"
        if self.schedule != "free" and self.scheduler is not None:
            lr_mult = self._raw_optimizer().param_groups[0].get("lr_mult") or 1
            header += f", lr: {self.scheduler.get_last_lr()[0] / lr_mult:.6f}"
        with open(f"{self.out_dir}/log.txt", "a") as log_out:
            log_out.write(
                header + "".join(lines) + (" - best!" if improved else "") + "\n"
            )
        table_file = f"{self.out_dir}/metrics.tsv"
        new = not os.path.exists(table_file)
        with open(table_file, "a") as f:
            if new:
                f.write("epoch\tsplit\tdataset\tgroup\tmetric\tvalue\n")
            f.writelines(table_rows)
        if dev_row is not None:
            log_file = f"{self.out_dir}/deviation_loss.tsv"
            new = not os.path.exists(log_file)
            with open(log_file, "a") as f:
                if new:
                    f.write("epoch\tcoverage_loss\tdeviation_loss\tlambda\tdev_share\n")
                f.write(dev_row)

    def _write_eqtl_aux(self, ei: int, tr_st: dict, va_st: dict, improved: bool) -> None:
        log_file = f"{self.out_dir}/eqtl_aux.tsv"
        new = not os.path.exists(log_file)
        s0, s1, s2, gn_sum, n_p, n_st = self._eqtl_epoch_sums
        tr_step_l = s0 / n_p if n_p > 0 else float("nan")
        tr_step_sign = s1 / n_p if n_p > 0 else float("nan")
        tr_step_act = s2 / n_p if n_p > 0 else float("nan")
        tr_step_gn = gn_sum / n_st if n_st > 0 else float("nan")
        cols = [
            "epoch",
            "lambda",
            "aux_steps",
            "aux_pairs",
            "step_l_margin",
            "step_sign",
            "step_active",
            "step_trunk_gn",
            "train_n",
            "train_l_margin",
            "train_sign",
            "train_spearman",
            "train_med_abs_s",
            "train_active",
            "valid_n",
            "valid_l_margin",
            "valid_sign",
            "valid_spearman",
            "valid_med_abs_s",
            "valid_active",
            "valid_sat_lo",
            "valid_sat_hi",
            "eval_sec",
            "best_eqtl",
        ]
        vals = [
            f"{ei}",
            f"{self.eqtl_aux.lam:.6g}",
            f"{int(n_st)}",
            f"{int(n_p)}",
            f"{tr_step_l:.6g}",
            f"{tr_step_sign:.6g}",
            f"{tr_step_act:.6g}",
            f"{tr_step_gn:.6g}",
            f"{tr_st['n']}",
            f"{tr_st['l_margin']:.6g}",
            f"{tr_st['sign_agree']:.6g}",
            f"{tr_st['spearman']:.6g}",
            f"{tr_st['med_abs_s']:.6g}",
            f"{tr_st['active_frac']:.6g}",
            f"{va_st['n']}",
            f"{va_st['l_margin']:.6g}",
            f"{va_st['sign_agree']:.6g}",
            f"{va_st['spearman']:.6g}",
            f"{va_st['med_abs_s']:.6g}",
            f"{va_st['active_frac']:.6g}",
            f"{va_st['sat_lo_frac']:.6g}",
            f"{va_st['sat_hi_frac']:.6g}",
            f"{tr_st['eval_sec'] + va_st['eval_sec']:.2f}",
            f"{int(improved)}",
        ]
        with open(log_file, "a") as f:
            if new:
                f.write("\t".join(cols) + "\n")
            f.write("\t".join(vals) + "\n")
        print(
            f"[eqtl_aux ep={ei}] "
            f"train(n={tr_st['n']}): L={tr_st['l_margin']:.5f} sign={tr_st['sign_agree']:.4f} rho={tr_st['spearman']:.4f} | "
            f"valid_f1(n={va_st['n']}): L={va_st['l_margin']:.5f} sign={va_st['sign_agree']:.4f} rho={va_st['spearman']:.4f} "
            f"(step_gn={tr_step_gn:.4g}, eval={tr_st['eval_sec'] + va_st['eval_sec']:.1f}s)"
            + (" *best_eqtl*" if improved else ""),
            flush=True,
        )

    def _atomic_save_state(self, path: str) -> None:
        tmp = f"{path}.tmp"
        torch.save(self.model.state_dict(), tmp)
        os.replace(tmp, path)

    def _save_snapshots(self, ei: int, improved: bool) -> None:
        """model_best.pth, model_best{ei}.pth (pruned to save_best_max) and periodic
        model_check{ei}.pth: the SeqNN model's state_dict at the schedule-free eval
        point, as Trainer._save_epoch writes them."""
        if improved:
            self._atomic_save_state(f"{self.out_dir}/model_best.pth")
            self._atomic_save_state(f"{self.out_dir}/model_best{ei}.pth")
            self.saved_best_files.append(f"model_best{ei}.pth")
            while len(self.saved_best_files) > self.save_best_max:
                os.remove(os.path.join(self.out_dir, self.saved_best_files.pop(0)))
        check = False
        if ei >= self.save_check_after_epoch and (
            self.save_check_after_epoch2 is None or ei < self.save_check_after_epoch2
        ):
            check = (
                self.save_check_epoch_rate is not None
                and ei % self.save_check_epoch_rate == 0
            )
        elif (
            self.save_check_after_epoch2 is not None
            and ei >= self.save_check_after_epoch2
        ):
            check = (
                self.save_check_epoch_rate2 is not None
                and ei % self.save_check_epoch_rate2 == 0
            )
        if check:
            self._atomic_save_state(f"{self.out_dir}/model_check{ei}.pth")

    # -- resume ----------------------------------------------------------------------
    # Resume is explicit, as in baskerville: last.ckpt holds the model, optimizer,
    # scheduler, this module's training state, the sampler position and every rank's
    # RNG state; on_fit_start loads it and tells Lightning the epoch to start at.
    # (Lightning's own checkpoint restore would re-run on_train_epoch_end after an
    # epoch-end save and skip on_train_epoch_start after a mid-epoch one.)

    def _train_windows_digests(self):
        return [
            ds.windows_digest()
            if getattr(ds, "unrestricted_seq_indexes", None) is not None
            else None
            for ds in self.train_data
        ]

    def save_resume_checkpoint(self) -> None:
        """Write out_dir/last.ckpt: the model, optimizer, scheduler and loop state, plus
        every rank's own state (RNG, model buffers, the epoch's partial train metrics,
        deviation-loss sums, dataset batch counts) under "ranks". One file, written
        atomically by rank 0, so any copy of it is a complete save: an upload-only sync
        that uploads files once they have settled (the Flyte runner) can't pair a
        last.ckpt with rank files of another save. Each rank first writes its state to
        last.rank{r}.pending.pt, which rank 0 reads and the rank then deletes.
        Collective: call on all ranks."""
        save_id = f"{self._global_step}-{int(self._epoch_done)}"
        rank = self.global_rank
        local = {
            "save_id": save_id,
            "rng": rng_state(),
            # this rank's buffers (BatchNorm running stats evolve per rank between
            # syncs, and the re-estimation before validation starts from them)
            "buffers": {k: v.detach().clone() for k, v in self.model.named_buffers()},
            "train_metrics": self.train_metrics,
            "dev_sums": [float(v) for v in self._dev_sums[:2]] + [self._dev_sums[2]],
            "eqtl_epoch_sums": list(self._eqtl_epoch_sums),
            "dataset_batches": list(self._dataset_batches),
        }
        pending = pending_state_path(self.out_dir, rank)
        torch.save(local, f"{pending}.tmp")
        os.replace(f"{pending}.tmp", pending)
        # tests: simulate a pod kill in the k-th save, after the rank files, before last.ckpt
        mid = os.environ.get("BASKERVILLE_PL_TEST_KILL_MID_SAVE")
        if mid:
            self._test_mid_saves = getattr(self, "_test_mid_saves", 0) + 1
            if self._test_mid_saves == int(mid):
                raise SimulatedInterrupt(f"killed during save {save_id}")
        self.trainer.strategy.barrier()
        if self.trainer.is_global_zero:
            world = self.trainer.world_size
            ranks = [
                torch.load(
                    pending_state_path(self.out_dir, r),
                    map_location="cpu",
                    weights_only=False,
                )
                for r in range(world)
            ]
            if any(x["save_id"] != save_id for x in ranks):
                raise RuntimeError(f"rank states of different saves in {self.out_dir}")
            state = {
                "format": "baskerville-lightning-v2",
                "save_id": save_id,
                "model": self.model.state_dict(),
                "optimizer": self._raw_optimizer().state_dict(),
                "scheduler": None
                if self.scheduler is None
                else self.scheduler.state_dict(),
                "epoch": self.current_epoch,
                "epoch_done": self._epoch_done,
                "position": self._epoch_step,
                "global_step": self._global_step,
                "valid_best": float(self.valid_best),
                "unimproved": self.unimproved,
                "saved_best_files": list(self.saved_best_files),
                "last_epoch": self.last_epoch,
                "world_size": world,
                "batch_size": self.batch_size,
                "seed": self.seed,
                "train_windows_digest": self._train_windows_digests(),
                "eqtl_aux": None
                if self.eqtl_aux is None
                else self.eqtl_aux.state_dict(),
                "ranks": ranks,
            }
            path = f"{self.out_dir}/last.ckpt"
            torch.save(state, f"{path}.tmp")
            os.replace(f"{path}.tmp", path)
        self.trainer.strategy.barrier()
        # this rank's pending file, and its files from earlier formats (per-save names,
        # c698392 and earlier; rotating slots, d4a3c5a)
        for f in os.listdir(self.out_dir):
            if re.fullmatch(rf"last\.rank{rank}\.(.+)\.pt", f):
                os.remove(os.path.join(self.out_dir, f))
        # tests: simulate a pod kill right after the k-th save of this process
        stop = os.environ.get("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES")
        if stop:
            self._test_saves = getattr(self, "_test_saves", 0) + 1
            if self._test_saves == int(stop):
                raise SimulatedInterrupt(f"stopped after save {save_id}")

    def on_fit_start(self) -> None:
        self._start_epoch = 0
        path = f"{self.out_dir}/last.ckpt"
        if not os.path.exists(path):
            # a run killed before its first checkpoint starts over
            if self.trainer.is_global_zero:
                truncate_logs(self.out_dir, 0)
                truncate_log(f"{self.out_dir}/eqtl_aux.tsv", "epoch", -1)
            if (
                self.eqtl_aux is not None
                and self.eqtl_aux.eval_before_train
                and self.trainer.is_global_zero
            ):
                tr_eqtl, va_eqtl = self.eqtl_aux.evaluate_train_and_valid(
                    self.model, model_di=self.model_di
                )
                self._write_eqtl_aux(-1, tr_eqtl, va_eqtl, False)
            return
        # on the device: rank states (metric states, buffers) go back where they were
        s = torch.load(path, map_location=self.device, weights_only=False)
        world = self.trainer.world_size
        if s["world_size"] != world and not self.allow_world_size_change:
            raise ValueError(
                f"checkpoint was written with {s['world_size']} devices, now {world}: "
                "the data order and global batch differ; pass "
                "--allow_world_size_change to resume anyway"
            )
        if s["batch_size"] != self.batch_size or s["seed"] != self.seed:
            raise ValueError("batch_size or seed differ from the checkpoint's")
        if list(s["train_windows_digest"]) != self._train_windows_digests():
            raise ValueError(
                "train_windows differ from the checkpoint's; use a new output directory"
            )
        self.model.load_state_dict(s["model"])
        self._raw_optimizer().load_state_dict(s["optimizer"])
        if s["scheduler"] is not None:
            self.scheduler.load_state_dict(s["scheduler"])
        self.valid_best = s["valid_best"]
        self.unimproved = 0 if self.reset_unimproved else s["unimproved"]
        self.saved_best_files = list(s["saved_best_files"])
        self.last_epoch = s["last_epoch"]
        self._global_step = s["global_step"]
        if self.eqtl_aux is not None and s.get("eqtl_aux") is not None:
            self.eqtl_aux.load_state_dict(s["eqtl_aux"])
        local = None
        if s["world_size"] == world:
            if "ranks" in s:
                local = s["ranks"][self.global_rank]
            else:  # per-save rank files (c698392 and earlier)
                local_path = (
                    f"{self.out_dir}/last.rank{self.global_rank}.{s['save_id']}.pt"
                )
                if not os.path.exists(local_path):
                    raise FileNotFoundError(
                        f"{local_path} (rank state of {path}) is missing"
                    )
                local = torch.load(
                    local_path, map_location=self.device, weights_only=False
                )
            if local["save_id"] != s["save_id"]:
                raise ValueError(
                    f"rank {self.global_rank} state is save {local['save_id']}, but "
                    f"{path} is save {s['save_id']}"
                )
        elif not s["epoch_done"]:
            raise ValueError(
                "a mid-epoch checkpoint can't resume on a different world size"
            )
        if s["epoch_done"]:
            self._start_epoch = s["epoch"] + 1
            if (
                self._start_epoch >= self.train_epochs_min
                and self.unimproved > self.patience
            ):
                # the run had stopped early (Trainer checks this at the loop top)
                self._start_epoch = self.train_epochs_max
        else:
            self._start_epoch = s["epoch"]
            self._pending = (
                s["epoch"],
                s["position"],
                local["dataset_batches"],
                local["dev_sums"],
                local.get("eqtl_epoch_sums", [0.0, 0.0, 0.0, 0.0, 0, 0]),
            )
            self.train_metrics = local["train_metrics"]
        # start Lightning's epoch loop at _start_epoch, as a fresh (not restarting) run
        progress = self.trainer.fit_loop.epoch_progress
        for tracker in (progress.total, progress.current):
            tracker.ready = tracker.started = self._start_epoch
            tracker.processed = tracker.completed = self._start_epoch
        if local is not None:
            set_rng_state(local["rng"])
            with torch.no_grad():
                for k, v in self.model.named_buffers():
                    v.copy_(local["buffers"][k])
        else:
            print("warning: RNG states not restored (world size changed)")
        if self.trainer.is_global_zero:
            # drop rows written after the checkpoint (a preempted epoch reruns)
            truncate_logs(self.out_dir, self._start_epoch)
            print(
                f"resumed from {path}: epoch {self._start_epoch}"
                + (f", step {self._pending[1]} of it" if self._pending else "")
            )
