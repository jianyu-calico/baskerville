"""Shared configs for the Lightning tests (toy data from test_output_loss_weights)."""

import json

import pandas as pd

from baskerville.dataset import SeqDataset
from tests.test_deviation_loss import cell_type_table, gene_bed
from tests.test_output_loss_weights import (
    NUM_TARGETS,
    POOL,
    make_data,
    tiny_params,
    write_group_table,
)

OVERLAY_SKIP_REASON = "pytorch_lightning not on PYTHONPATH (pinned overlay)"


def group_weights(tmp_path, data_dir):
    """Per-assay class weights: 'hot' on bins 0-1 of every window (rna 3, dnase 0.5,
    chip 1), 'bg' elsewhere; plus per-window sample weights on three windows."""
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    rows = [(c, s, s + 2 * POOL, "hot") for c, s, _, _ in bed.itertuples(index=False)]
    bed_file = tmp_path / "classes.bed"
    pd.DataFrame(rows).sort_values([0, 1]).to_csv(
        bed_file, sep="\t", header=False, index=False
    )
    tsv = write_group_table(
        tmp_path,
        {
            "bg": {"rna": 1, "dnase": 1, "chip": 1},
            "hot": {"rna": 3, "dnase": 0.5, "chip": 1},
        },
    )
    sw = tmp_path / "sample_weights.tsv"
    sel = bed.iloc[[0, 3, 5]]
    pd.DataFrame(
        {"chrom": sel[0], "start": sel[1], "end": sel[2], "weight": [4.0, 0.5, 2.0]}
    ).to_csv(sw, sep="\t", index=False)
    return {
        "bin_classes": str(bed_file),
        "class_weights": str(tsv),
        "default_class": "bg",
        "sample_weights": str(sw),
    }


def rna_data(root):
    """make_data with every track RNA (for the deviation loss)."""
    data = make_data(root)
    targets = pd.read_csv(data / "targets.txt", sep="\t", index_col=0)
    targets["assay"] = "rna"
    targets.to_csv(data / "targets.txt", sep="\t")
    return data


def deviation_config(tmp_path, data_dir, lam=0.5):
    return {
        "lambda": lam,
        "cell_types": str(cell_type_table(tmp_path)),
        "bin_classes": str(gene_bed(tmp_path, data_dir)),
        "threshold": 0.5,
    }


def params(epochs=3, seed=1, **train):
    p = tiny_params(epochs)
    p["train"]["seed"] = seed
    p["train"]["progress_bar"] = False
    p["train"].update(train)
    return p


def schedule_free(p, warmup=3):
    p["train"].update(
        {
            "optimizer": "adamw",
            "schedule": "free",
            "warmup_steps": warmup,
            "weight_decay": 0.01,
            "beta2": 0.99,
            "global_clipnorm": 0.05,  # small: clipping is active
            "eval_prep_batches": 2,
            "weight_decay_rules": [
                {"regex": "bias", "weight_decay": 0.0},
                {"regex": "norm.*weight", "weight_decay": 0.0001},
                {"regex": "heads.*weight", "weight_decay": 0.0001, "lr_mult": 0.5},
            ],
        }
    )
    return p


def two_heads(p):
    """Two coverage heads (human + mouse style), one per data directory."""
    head = p["model"].pop("head_human")
    p["model"]["heads_cov"] = [head, dict(head)]
    return p


def no_batchnorm(p):
    for block in p["model"]["trunk"]:
        block["norm_type"] = None
    for key in ("head_human",):
        if key in p["model"]:
            p["model"][key]["norm_type"] = None
    for head in p["model"].get("heads_cov", []):  # two_heads moves head_human here
        head["norm_type"] = None
    return p


def qmap_data(root):
    """make_data with one 3-track RNA description group (a pair, b, c) for the qmap
    cross-track term (the assay column, used by the loss weights, is unchanged), and
    target_hist written to the zarrs."""
    from baskerville.dataset import write_target_hist

    data = make_data(root)
    targets = pd.read_csv(data / "targets.txt", sep="\t", index_col=0)
    targets["description"] = ["RNA:a", "RNA:a", "RNA:b", "RNA:c"]
    targets.to_csv(data / "targets.txt", sep="\t")
    write_target_hist(str(data), processes=1)
    return data


def e022_tree(p, tmp_path, data, weighted=True):
    """E022 lin09's loss on the toy model: poisson_tree with split_step 0.09 (knee 2
    for 64 bins), qmap proj with one weight per dataset (two heads, as hg38 + mm10),
    schedule-free; per-assay class + sample weights on dataset 0 only."""
    schedule_free(p)
    two_heads(p)
    p["train"].pop("total_weight", None)
    p["train"].update(
        {
            "loss": "poisson_tree",
            "split_step": 0.09,
            "split_knee": 2,
            "qmap_form": "proj",
            "qmap_weight": [0.057, 0.02772],
            "spec_group_min": 2,
        }
    )
    if weighted:
        p["train"]["loss_weights"] = dict(group_weights(tmp_path, data), dataset=0)
    return p


def write_params(tmp_path, p, name):
    pf = tmp_path / f"{name}.json"
    pf.write_text(json.dumps(p))
    return pf


def train_dataset(data_dir, class_map=None, unit_map=None):
    return SeqDataset(
        str(data_dir),
        "train",
        mode="train",
        fold=0,
        class_map=class_map,
        unit_map=unit_map,
    )


__all__ = ["NUM_TARGETS", "make_data"]
