#!/usr/bin/env python
# Copyright 2023 Calico Life Sciences LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
import argparse
import json
import os
import random
import shutil

import numpy as np
import torch  # needed due to numpy interaction

from baskerville import dataset
from baskerville import loss_weights
from baskerville import seqnn
from baskerville import trainer
from baskerville.helpers import train_gcs

"""
hound_train

Train Hound model using given parameters and data.
"""


def select_rows(ds, config, strict: bool = False, what: str = "selection") -> np.ndarray:
    """Example indexes of ``ds`` selected by ``config`` = {chroms: [...]} and/or
    {bed: path, exclude_bed: path} (rows matched by chrom start end in sequences.bed);
    all of them for an empty config. Selections combine by intersection.

    ``bed`` rows that match none of ``ds``'s examples (misnamed chromosomes, wrong
    coordinates, rows of another split) and ``exclude_bed`` rows absent from
    sequences.bed altogether raise with ``strict`` and are reported otherwise: an
    exclusion that silently excludes nothing would corrupt a subset comparison."""
    keep = np.arange(len(ds))
    if config.get("chroms"):
        keep = np.intersect1d(keep, loss_weights.rows_on_chroms(ds, config["chroms"]))
    for key, invert in (("bed", False), ("exclude_bed", True)):
        if not config.get(key):
            continue
        idx, unmatched = loss_weights.rows_in_bed(
            ds, config[key], invert=invert, return_unmatched=True
        )
        if invert and unmatched:
            # excluding a window of another split is harmless: only rows that are in
            # no split (not in sequences.bed at all) point to a naming / coordinate error
            everywhere = set(
                zip(ds.seqs_bed["chrom"].astype(str), ds.seqs_bed["start"].astype(int),
                    ds.seqs_bed["end"].astype(int))
            )
            unmatched = [r for r in unmatched if r not in everywhere]
        if unmatched:
            msg = (
                f"{what}: {len(unmatched)} rows of {key} {config[key]} match no window of "
                f"this dataset, e.g. {unmatched[:3]}; check chromosome names, coordinates "
                "(sequences.bed rows) and the split"
            )
            if strict:
                raise ValueError(msg + ' (set "strict": false to allow)')
            print(f"warning: {msg}")
        keep = np.intersect1d(keep, idx)
    return keep


def early_stop_subset(valid, train_params):
    """The validation set used for early stopping: all of it, or the windows selected
    by ``train_params["early_stop_valid"]`` (see ``select_rows``)."""
    config = train_params.get("early_stop_valid") or {}
    if not config:
        return valid
    keep = select_rows(valid, config, what="early_stop_valid")
    if len(keep) == 0:
        raise ValueError("early_stop_valid selects no validation windows")
    print(f"early stopping on {len(keep)} of {len(valid)} validation windows")
    return torch.utils.data.Subset(valid, keep.tolist())


def restrict_train_windows(train_data, train_params, out_dir):
    """Train on a subset of windows: ``train_params["train_windows"]`` (see
    ``select_rows``; ``strict``, default true, raises on BED rows that match no
    training window) restricts each training dataset in place, before the trainer sets
    up sample / class weights (which then normalise over the kept windows). The trainer
    writes the kept windows to ``out_dir/train_windows.bed`` after its resume check;
    their digest is saved in the checkpoint and checked on resume.

    For subset sweeps, set ``deviation_loss.denominators`` in the config: estimated
    denominators would come from each subset and differ between runs."""
    config = train_params.get("train_windows") or {}
    if not config:
        return
    if len(train_data) != 1:
        raise ValueError("train_windows supports a single data directory")
    ds = train_data[0]
    if ds.seq_indexes is None:
        raise ValueError("train_windows needs sequences.bed matching the zarr files")
    keep = select_rows(
        ds, config, strict=bool(config.get("strict", True)), what="train_windows"
    )
    if len(keep) == 0:
        raise ValueError("train_windows selects no training windows")
    n = len(ds)
    ds.restrict(keep)
    print(f"training on {len(keep)} of {n} training windows")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a model.")
    parser.add_argument(
        "-o",
        "--out_dir",
        default="train_out",
        help="Output directory [Default: %(default)s]",
    )
    parser.add_argument(
        "-w",
        "--whole",
        action="store_true",
        help="Use whole dataset for training, without validation [Default: %(default)s]",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Cross-fold index to hold out as test. Required when data dir contains "
        "examples/fold*.zarr [Default: %(default)s]",
    )
    parser.add_argument(
        "--cross",
        type=int,
        default=0,
        help="Cross replicate index; valid fold = (fold + 1 + cross) %% num_folds "
        "[Default: %(default)s]",
    )
    parser.add_argument("params_file", help="JSON file with model parameters")
    parser.add_argument(
        "data_dirs", nargs="+", help="Train/valid/test data directorie(s)"
    )
    args = parser.parse_args(argv)

    # detect folds vs legacy split layout from the first data dir
    num_folds = dataset.discover_num_folds(args.data_dirs[0])
    if num_folds is not None and args.fold is None:
        parser.error(
            f"{args.data_dirs[0]}/examples/ contains fold*.zarr ({num_folds} folds); "
            "--fold is required."
        )
    if num_folds is None and args.fold is not None:
        parser.error(
            f"--fold given but {args.data_dirs[0]}/examples/ has no fold*.zarr; "
            "drop --fold or use a folds-mode data directory."
        )

    os.makedirs(args.out_dir, exist_ok=True)
    if args.params_file != f"{args.out_dir}/params.json":
        shutil.copy(args.params_file, f"{args.out_dir}/params.json")

    # read model parameters
    with open(args.params_file) as params_open:
        params = json.load(params_open)

    # optional data cropping
    extra_crop_bp = params["train"].get("extra_crop_bp", None)
    extra_crop_bins = params["train"].get("extra_crop_bins", None)

    # optional seed: model init here, data order/augmentation in the trainer
    seed = params["train"].get("seed", None)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    # optional output-loss weights over region classes (see loss_weights.py)
    lw = params["train"].get("loss_weights", {}) or {}
    dev = params["train"].get("deviation_loss", {}) or {}
    pd_cfg = params["train"].get("promoter_dropout") or {}
    if float(pd_cfg.get("p_gene", 0.0)) > 0:
        parser.error(
            "train.promoter_dropout is supported by hound_train_pl; use hound_train_pl"
        )
    unit_map = None
    meta = lw.get("meta_valid") or {}
    if float(dev.get("lambda", 0.0)) != 0 or float(meta.get("dev_lambda", 0.0)) != 0:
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

    # log fold assignment when in folds mode
    if args.fold is not None:
        splits = dataset.compute_fold_splits(num_folds, args.fold, args.cross)
        folds_log = {
            "fold": args.fold,
            "cross": args.cross,
            "num_folds": num_folds,
            "test_fold": splits["test"],
            "valid_fold": splits["valid"],
            "train_folds": splits["train"],
            "data_dirs": [os.path.abspath(d) for d in args.data_dirs],
        }
        print(f"[folds] {json.dumps(folds_log)}")
        with open(f"{args.out_dir}/folds.json", "w") as f:
            json.dump(folds_log, f, indent=2)

    # read datasets
    train_data = []
    eval_data = []
    for di, data_dir in enumerate(args.data_dirs):
        ds_class_map = class_map if di == lw_di else None
        if args.whole:
            train_data.append(
                dataset.SeqDataset(
                    data_dir,
                    split_label="*",
                    mode="train",
                    class_map=ds_class_map,
                    unit_map=unit_map,
                    extra_crop_bp=extra_crop_bp,
                    extra_crop_bins=extra_crop_bins,
                    fold=args.fold,
                    cross=args.cross,
                )
            )
        else:
            # load train data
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

            # load eval data
            valid = dataset.SeqDataset(
                data_dir,
                split_label="valid",
                mode="eval",
                extra_crop_bp=extra_crop_bp,
                extra_crop_bins=extra_crop_bins,
                fold=args.fold,
                cross=args.cross,
            )
            eval_data.append(early_stop_subset(valid, params["train"]))

    # optional training-window subset (Datamodels / Shapley fine-tunes)
    restrict_train_windows(train_data, params["train"], args.out_dir)

    ################################################################

    # GCP backend: restore any prior checkpoint from GCS into out_dir (so the
    # trainer's auto-resume picks it up) and sync out_dir to GCS each epoch.
    # Inert off-GCP (env vars unset).
    checkpoint_callback = None
    prune_callback = None
    gcs_dest = train_gcs.resolve_gcs_dest(args.out_dir)
    if gcs_dest is not None:
        if train_gcs.restore_outdir(args.out_dir, gcs_dest):
            print(f"[gcs] restored prior checkpoint from {gcs_dest}")
        else:
            print(f"[gcs] no prior checkpoint at {gcs_dest}; starting fresh")
        checkpoint_callback = train_gcs.make_sync_callback(args.out_dir, gcs_dest)
        prune_callback = train_gcs.make_prune_callback(gcs_dest)

    # initialize model
    seqnn_model = seqnn.SeqNN(params["model"])

    # optional start from given model weights with a fresh optimizer; a checkpoint
    # in out_dir (resume) takes precedence when the trainer starts
    init_model = params["train"].get("init_model")
    if init_model and not os.path.exists(f"{args.out_dir}/checkpoint.pth"):
        seqnn_model.restore(
            init_model,
            trunk_only=bool(params["train"].get("init_model_trunk_only", False)),
        )
        print(f"initialized model weights from {init_model}")

    # initialize trainer
    # meta-validation windows for online-reweighting hooks (valid split, with the
    # class and unit maps so hooks get bin labels and unit masks)
    meta_data = None
    if meta:
        if len(args.data_dirs) > 1 or args.whole:
            parser.error("loss_weights.meta_valid needs one data directory, no --whole")
        meta_data = dataset.SeqDataset(
            args.data_dirs[0],
            split_label="valid",
            mode="eval",
            class_map=class_map,
            unit_map=unit_map,
            extra_crop_bp=extra_crop_bp,
            extra_crop_bins=extra_crop_bins,
            fold=args.fold,
            cross=args.cross,
        )

    if meta_data is not None and eval_data:
        # the windows that steer the weights must not also pick the epoch
        stop = eval_data[0]
        stop_idx = set(
            stop.indices
            if isinstance(stop, torch.utils.data.Subset)
            else range(len(stop))
        )
        meta_idx = set(loss_weights.rows_in_bed(meta_data, meta["bed"]).tolist())
        overlap = stop_idx & meta_idx
        if overlap:
            parser.error(
                f"{len(overlap)} meta_valid windows are in the early-stopping set; "
                "restrict it with train.early_stop_valid (chroms, bed or exclude_bed)"
            )

    seqnn_trainer = trainer.Trainer(
        params["train"],
        train_data,
        eval_data,
        args.out_dir,
        checkpoint_callback=checkpoint_callback,
        prune_callback=prune_callback,
        meta_data=meta_data,
    )

    # train
    seqnn_trainer.fit(seqnn_model)


################################################################################
# __main__
################################################################################
if __name__ == "__main__":
    main()
