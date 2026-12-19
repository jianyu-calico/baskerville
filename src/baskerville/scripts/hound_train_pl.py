#!/usr/bin/env python
"""hound_train_pl

Train a SeqNN model with PyTorch Lightning on 1-8 GPUs of one node (DDP), from the
same params JSON and data directories as hound_train. Writes hound_train's outputs
(log.txt, metrics.tsv, model_best*.pth, COMPLETE / FAILED, progress.json) and a
Lightning resume checkpoint, last.ckpt (rerun the same command to resume).

Run as ``python -m baskerville.scripts.hound_train_pl``; with --devices > 1 Lightning
starts one process per GPU by re-running that command. Needs pytorch_lightning on
PYTHONPATH (the pinned overlay). See src/baskerville/lightning/.
"""

import argparse
import json
import os
import random
import shutil
import sys

import numpy as np
import torch

from baskerville import dataset, loss_weights, otf_rle6, seqnn
from baskerville.scripts.hound_train import early_stop_subset, restrict_train_windows

MULTI_GPU_LR_RULES = ("sqrt", "none")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a model with Lightning.")
    parser.add_argument("-o", "--out_dir", default="train_out")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--cross", type=int, default=0)
    parser.add_argument(
        "--devices", type=int, default=1, help="GPUs (processes) on this node"
    )
    parser.add_argument(
        "--accelerator",
        default="auto",
        help="auto, gpu or cpu (cpu: DDP over gloo, for tests)",
    )
    parser.add_argument(
        "--allow_world_size_change",
        action="store_true",
        help="resume a checkpoint written with a different number of devices",
    )
    parser.add_argument(
        "--otf_rle6_dirs",
        nargs="+",
        default=None,
        help="opt-in Pos-Major 1 bp RLE6 store dirs (one per data_dir)",
    )
    parser.add_argument("params_file")
    parser.add_argument("data_dirs", nargs="+")
    return parser, parser.parse_args(argv)


def build_datasets(args, params, parser, num_folds: int | None = None):
    """Train / eval datasets as hound_train builds them (no --whole, no meta set)."""
    train_params = params["train"]
    otf_cfg = train_params.get("otf_rle6") or {}
    use_otf = bool(otf_cfg.get("enabled", False)) or (args.otf_rle6_dirs is not None)
    if use_otf:
        store_dirs = args.otf_rle6_dirs or otf_cfg.get("store_dirs")
        fastas = otf_cfg.get("fastas")
        if not store_dirs or len(store_dirs) != len(args.data_dirs):
            parser.error("otf_rle6 requires one store_dir per data_dir")
        if not fastas or len(fastas) != len(args.data_dirs):
            parser.error("otf_rle6 requires train.otf_rle6.fastas (one per data_dir)")
        umap_beds = otf_cfg.get("umap_beds") or [None] * len(args.data_dirs)
    extra_crop_bp = train_params.get("extra_crop_bp", None)
    extra_crop_bins = train_params.get("extra_crop_bins", None)
    lw = train_params.get("loss_weights", {}) or {}
    dev = train_params.get("deviation_loss", {}) or {}
    unit_map = None
    if float(dev.get("lambda", 0.0)) != 0:
        if len(args.data_dirs) > 1:
            parser.error("the deviation loss supports a single data directory")
        unit_map = loss_weights.RegionClassMap.unit_map(
            dev["bin_classes"], dev.get("unit_classes", ["gene_var", "gene_const"])
        )
    # one region-class BED / sequence-weight table is keyed to one genome's windows
    try:
        lw_di = loss_weights.weighted_dataset(lw, len(args.data_dirs))
    except ValueError as e:
        parser.error(str(e))
    class_map = None
    if lw.get("bin_classes"):
        class_map = loss_weights.RegionClassMap.from_files(
            lw["bin_classes"], lw["class_weights"], lw.get("default_class")
        )
    train_data, eval_data = [], []
    for di, data_dir in enumerate(args.data_dirs):
        ds_class_map = class_map if di == lw_di else None
        if use_otf:
            train_data.append(
                otf_rle6.PosMajorRLE6Dataset(
                    data_dir,
                    store_dir=store_dirs[di],
                    fasta_path=fastas[di],
                    split_label="train",
                    mode="train",
                    fold=args.fold,
                    cross=args.cross,
                    num_folds=num_folds,
                    umap_bed=umap_beds[di],
                    do_umap=bool(otf_cfg.get("do_umap", True)),
                    do_round3=bool(otf_cfg.get("do_round3", False)),
                    extra_crop_bp=extra_crop_bp,
                    extra_crop_bins=extra_crop_bins,
                    class_map=ds_class_map,
                    unit_map=unit_map,
                )
            )
            if args.fold is not None and num_folds is not None:
                splits = dataset.compute_fold_splits(num_folds, args.fold, args.cross)
                valid_split_label = f"fold{splits['valid']}"
                valid_fold_arg = None
            else:
                valid_split_label = "valid"
                valid_fold_arg = args.fold
            valid = dataset.SeqDataset(
                data_dir,
                split_label=valid_split_label,
                mode="eval",
                extra_crop_bp=extra_crop_bp,
                extra_crop_bins=extra_crop_bins,
                fold=valid_fold_arg,
                cross=args.cross,
            )
        else:
            train_data.append(
                dataset.SeqDataset(
                    data_dir,
                    split_label="train",
                    mode="train",
                    class_map=ds_class_map,
                    unit_map=unit_map,
                    extra_crop_bp=extra_crop_bp,
                    extra_crop_bins=extra_crop_bins,
                    fold=args.fold,
                    cross=args.cross,
                )
            )
            valid = dataset.SeqDataset(
                data_dir,
                split_label="valid",
                mode="eval",
                extra_crop_bp=extra_crop_bp,
                extra_crop_bins=extra_crop_bins,
                fold=args.fold,
                cross=args.cross,
            )
        eval_data.append(early_stop_subset(valid, train_params))
    return train_data, eval_data


def main(argv=None):
    import pytorch_lightning as pl  # noqa: PLC0415  (overlay; fail late with a clear trace)
    from pytorch_lightning.strategies import DDPStrategy  # noqa: PLC0415

    from baskerville.lightning.module import SeqNNModule  # noqa: PLC0415

    parser, args = parse_args(argv)
    rank0 = int(os.environ.get("LOCAL_RANK", "0")) == 0

    if (
        os.environ.get("BASKERVILLE_REQUIRE_CUDA") == "1"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("BASKERVILLE_REQUIRE_CUDA=1 but no CUDA device is available")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.params_file) as f:
        params = json.load(f)
    train_params = params["train"]
    otf_cfg = train_params.get("otf_rle6") or {}
    use_otf = bool(otf_cfg.get("enabled", False)) or (args.otf_rle6_dirs is not None)

    if use_otf:
        num_folds = otf_rle6.discover_num_folds_from_bed(args.data_dirs[0])
    else:
        num_folds = dataset.discover_num_folds(args.data_dirs[0])
    if num_folds is not None and args.fold is None:
        parser.error("data dir has folds; --fold is required")
    if num_folds is None and args.fold is not None:
        parser.error("--fold given but the data dir has no folds")

    if args.devices > 1:
        rule = train_params.get("multi_gpu_lr_rule")
        if rule not in MULTI_GPU_LR_RULES:
            parser.error(
                f"--devices {args.devices}: set train.multi_gpu_lr_rule to one of "
                f"{MULTI_GPU_LR_RULES} and state learning_rate and warmup_steps for the "
                f"global batch {args.devices} x {train_params['batch_size']} explicitly "
                "(they are not rescaled automatically)"
            )

    if rank0:
        if args.params_file != f"{args.out_dir}/params.json":
            shutil.copy(args.params_file, f"{args.out_dir}/params.json")
        if args.fold is not None:
            splits = dataset.compute_fold_splits(num_folds, args.fold, args.cross)
            with open(f"{args.out_dir}/folds.json", "w") as f:
                json.dump(
                    {
                        "fold": args.fold,
                        "cross": args.cross,
                        "num_folds": num_folds,
                        "test_fold": splits["test"],
                        "valid_fold": splits["valid"],
                        "train_folds": splits["train"],
                        "data_dirs": [os.path.abspath(d) for d in args.data_dirs],
                    },
                    f,
                    indent=2,
                )
        with open(f"{args.out_dir}/lightning_env.json", "w") as f:
            json.dump(
                {
                    "argv": sys.argv,
                    "devices": args.devices,
                    "pytorch_lightning": pl.__version__,
                    "pytorch_lightning_file": pl.__file__,
                    "torch": torch.__version__,
                    "baskerville_src_sha256": os.environ.get("BASKERVILLE_SRC_SHA256"),
                },
                f,
                indent=2,
            )

    # model init seeded as in hound_train (same on every rank)
    seed = train_params.get("seed", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    train_data, eval_data = build_datasets(args, params, parser, num_folds=num_folds)
    restrict_train_windows(
        train_data, train_params, args.out_dir if rank0 else os.devnull
    )
    if rank0:
        for ds in train_data:
            if getattr(ds, "unrestricted_seq_indexes", None) is not None:
                ds.seqs_bed.iloc[ds.seq_indexes][["chrom", "start", "end"]].to_csv(
                    f"{args.out_dir}/train_windows.bed",
                    sep="\t",
                    header=False,
                    index=False,
                )
                break

    seqnn_model = seqnn.SeqNN(params["model"])
    resume = f"{args.out_dir}/last.ckpt"
    init_model = train_params.get("init_model")
    if init_model and not os.path.exists(resume):
        seqnn_model.restore(
            init_model,
            trunk_only=bool(train_params.get("init_model_trunk_only", False)),
        )
        print(f"initialized model weights from {init_model}")

    module = SeqNNModule(
        train_params,
        seqnn_model,
        train_data,
        eval_data,
        args.out_dir,
        allow_world_size_change=args.allow_world_size_change,
    )
    if args.devices > 1:
        # buffers (BatchNorm running stats) stay per rank and are averaged before each
        # validation (SeqNNModule._eval_prep), so resume doesn't depend on when DDP
        # would broadcast them; heads of other datasets get no gradient in a step
        strategy = DDPStrategy(
            find_unused_parameters=len(train_data) > 1, broadcast_buffers=False
        )
    else:
        strategy = "auto"
    logger = pl.loggers.CSVLogger(
        args.out_dir, name="lightning_logs", version=f"run{_run_index(args.out_dir)}"
    )
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        num_nodes=1,
        strategy=strategy,
        precision="32-true",
        max_epochs=train_params.get("train_epochs_max", 10000),
        limit_train_batches=train_params.get("train_batches_max") or 1.0,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        use_distributed_sampler=False,
        logger=logger,
        log_every_n_steps=train_params.get("log_every_n_steps", 50),
        enable_progress_bar=train_params.get("progress_bar", True),
        enable_model_summary=False,
        default_root_dir=args.out_dir,
    )
    # resume from out_dir/last.ckpt is handled by the module (on_fit_start)
    trainer.fit(module)

    if trainer.is_global_zero:
        if module.loss_nan:
            with open(f"{args.out_dir}/FAILED", "w") as f:
                json.dump({"reason": "loss_nan", "epoch": module.last_epoch}, f)
        else:
            reason = (
                "early_stop" if module.unimproved > module.patience else "max_epochs"
            )
            with open(f"{args.out_dir}/COMPLETE", "w") as f:
                json.dump(
                    {
                        "epoch": module.last_epoch,
                        "valid_best": float(module.valid_best),
                        "reason": reason,
                    },
                    f,
                )
    return module


def _run_index(out_dir: str) -> int:
    """A new CSVLogger version per launch, so a resume doesn't overwrite step logs.
    Same on every rank: counted before any rank creates its directory."""
    logs = os.path.join(out_dir, "lightning_logs")
    if not os.path.isdir(logs):
        return 0
    return len([d for d in os.listdir(logs) if d.startswith("run")])


if __name__ == "__main__":
    main()
