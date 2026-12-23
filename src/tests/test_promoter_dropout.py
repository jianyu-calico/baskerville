"""Unit tests for per-gene local promoter input dropout with assay-selective loss masking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from baskerville import dataset, metrics, promoter_dropout
from baskerville.lightning import data as pl_data
from baskerville.lightning import science
from baskerville.scripts import hound_train_pl
from baskerville.types import ModelOutput
from tests import lightning_helpers as H

# Mirror E022 assays (dnase, atac, chip, cage masked; rna, rna3 kept active)
# and include >= 20 tracks per group when testing QmapCrossTrackLoss.
E022_LOSS = dict(split_knee=4, split_step=0.09, weight_range=10, weight_exp=8)


def _make_multiasay_data(
    root: Path,
    *,
    num_seqs_per_fold: int = 4,
    num_folds: int = 3,
    seq_len: int = 2048,
    pool_width: int = 32,
    tracks_per_assay: int = 2,
    seed: int = 0,
    with_hist: bool = False,
) -> Path:
    """Create a minimal zarr dataset with all 6 E022 assays (dnase, atac, chip, cage, rna, rna3)."""
    rng = np.random.default_rng(seed)
    target_len = seq_len // pool_width
    assays = ["dnase", "atac", "chip", "cage", "rna", "rna3"]
    rows = []
    t_idx = 0
    for a in assays:
        for k in range(tracks_per_assay):
            rows.append(
                {
                    "identifier": f"{a}_{k}",
                    "assay": a,
                    "group": a,
                    "strand_pair": t_idx,
                    "description": f"{a}:{k}",
                }
            )
            t_idx += 1
    targets_df = pd.DataFrame(rows)
    num_targets = len(targets_df)

    root.mkdir(parents=True, exist_ok=True)
    (root / "examples").mkdir(exist_ok=True)
    targets_df.to_csv(root / "targets.txt", sep="\t")
    with open(root / "statistics.json", "w") as f:
        json.dump(
            {
                "num_targets": num_targets,
                "seq_length": seq_len,
                "target_length": target_len,
                "pool_width": pool_width,
                "crop_bp": 0,
                "seq_depth": 4,
            },
            f,
        )

    bed_rows = []
    hists = np.zeros((num_targets, dataset.NUM_HIST_BINS), dtype=np.int64)
    for fi in range(num_folds):
        seqs = rng.integers(0, 4, size=(num_seqs_per_fold, seq_len), dtype=np.uint8)
        targs = (
            rng.uniform(0.1, 4.0, size=(num_seqs_per_fold, num_targets, target_len))
            .astype(np.float16)
        )
        if with_hist:
            bits = targs.view(np.uint16)
            for ti in range(num_targets):
                hists[ti] += np.bincount(
                    bits[:, ti, :].ravel(), minlength=dataset.NUM_HIST_BINS
                )
        z = zarr.open(str(root / "examples" / f"fold{fi}.zarr"), mode="w")
        z.create_array("sequence", data=seqs)
        z.create_array("target", data=targs)
        for si in range(num_seqs_per_fold):
            start = (fi * num_seqs_per_fold + si) * (seq_len * 2) + 10000
            bed_rows.append(("chr1", start, start + seq_len, f"fold{fi}"))

    if with_hist:
        for fi in range(num_folds):
            z = zarr.open(str(root / "examples" / f"fold{fi}.zarr"), mode="r+")
            z.create_array("target_hist", data=hists)

    pd.DataFrame(bed_rows).to_csv(
        root / "sequences.bed", sep="\t", header=False, index=False
    )
    return root


def _write_tss_bed(path: Path, tss_coords: list[tuple[str, int, str]]) -> Path:
    rows = [(c, t, t + 1, f"gene_{i}", 0, s) for i, (c, t, s) in enumerate(tss_coords)]
    pd.DataFrame(rows).to_csv(path, sep="\t", header=False, index=False)
    return path


def _tiny_e022_params(
    num_targets_list: list[int],
    *,
    seq_len: int = 2048,
    epochs: int = 2,
    qmap_weight=0,
    promoter_dropout_cfg=None,
    num_workers: int = 0,
):
    model = {
        "seq_length": seq_len,
        "act_func": "silu",
        "trunk": [
            {
                "name": "ConvDNA",
                "out_channels": 16,
                "kernel_size": 7,
                "pool_size": 4,
            },
            {
                "name": "ConvTower",
                "in_channels": 16,
                "out_channels": 16,
                "kernel_size": 5,
                "divisible_by": 8,
                "pool_size": 2,
                "repeat": 3,
            },
        ],
    }
    if len(num_targets_list) == 1:
        model["head_human"] = {
            "name": "Final",
            "in_channels": 16,
            "num_targets": num_targets_list[0],
        }
    else:
        model["head_human"] = {
            "name": "Final",
            "in_channels": 16,
            "num_targets": num_targets_list[0],
        }
        model["head_mouse"] = {
            "name": "Final",
            "in_channels": 16,
            "num_targets": num_targets_list[1],
        }
    train = {
        "batch_size": 2,
        "optimizer": "adamw",
        "schedule": "free",
        "learning_rate": 0.005,
        "warmup_steps": 4,
        "train_epochs_max": epochs,
        "loss": "poisson_tree",
        "split_knee": 4,
        "split_step": 0.09,
        "weight_range": 10,
        "weight_exp": 8,
        "qmap_form": "proj",
        "qmap_weight": qmap_weight,
        "spec_group_min": 4,
        "mix_dtype": "bfloat16",
        "num_workers": num_workers,
        "num_eval_workers": 0,
        "compile": False,
        "seed": 7,
        "progress_bar": False,
        "stop_stat": {"r": 1},
    }
    if promoter_dropout_cfg is not None:
        train["promoter_dropout"] = promoter_dropout_cfg
    return {"train": train, "model": model}


# -- 1. Exact-bp alignment across shift in {-1, 0, +1} and rc in {False, True} ----


@pytest.mark.parametrize("shift", [-1, 0, 1])
@pytest.mark.parametrize("ex_rc", [False, True])
def test_exact_bp_alignment_shift_and_rc(tmp_path, shift, ex_rc):
    data_dir = _make_multiasay_data(tmp_path / "d", seq_len=2048, pool_width=32)
    seqs_bed = dataset.read_seqs_bed(data_dir / "sequences.bed")
    train_rows = seqs_bed[seqs_bed["label"] == "fold2"].reset_index(drop=True)
    # Place 4 tricky TSSs for each window:
    #   (a) strictly interior (non-bin-aligned offset 517)
    #   (b) near left edge (ws + 40, mask clipped at 0)
    #   (c) outside right edge by 50 bp (we + 50, mask radius 160 enters right edge!)
    #   (d) exact bin boundary (ws + 1024)
    tss_list = []
    for row in train_rows.itertuples(index=False):
        ws, we = int(row.start), int(row.end)
        tss_list.extend(
            [
                (row.chrom, ws + 517, "+"),
                (row.chrom, ws + 40, "-"),
                (row.chrom, we + 50, "+"),
                (row.chrom, ws + 1024, "-"),
            ]
        )
    tss_bed = _write_tss_bed(tmp_path / "tss.bed", tss_list)

    pd_obj = promoter_dropout.PromoterDropout.from_bed(
        tss_bed, p_gene=1.0, radius_bp=160, fill="N", seed=123
    )
    ds_base = dataset.SeqDataset(str(data_dir), "train", mode="train", fold=0)
    ds_drop = dataset.SeqDataset(
        str(data_dir), "train", mode="train", fold=0, promoter_dropout=pd_obj
    )

    W = ds_drop.pool_width
    L_bp = ds_drop.seq_length
    L_bins = ds_drop.target_length

    for i in range(len(ds_drop)):
        b_base = ds_base[(i, shift, ex_rc)]
        b_drop = ds_drop[(i, shift, ex_rc, 3)]
        assert b_base.prom_mask_bins is None
        assert b_drop.prom_mask_bins is not None
        assert b_drop.prom_mask_bins.shape == (L_bins,)
        assert b_drop.prom_mask_bins.dtype == torch.bool

        # Bases changed by promoter dropout (base sequences have no natural N's)
        diff_bp = (b_drop.sequence != b_base.sequence).any(dim=0)  # (L_bp,)
        assert diff_bp.any(), "expected masked bases"
        # Every promoter-masked base must be all-zero [0, 0, 0, 0]
        assert (b_drop.sequence[:, diff_bp] == 0).all()
        # Every non-masked base must be identical to unmasked baseline
        assert torch.equal(b_drop.sequence[:, ~diff_bp], b_base.sequence[:, ~diff_bp])

        # Exact bin-level parity: bin b is True iff any of its 32 bases were masked by dropout
        expected_bins = diff_bp.view(L_bins, W).any(dim=1)
        assert torch.equal(b_drop.prom_mask_bins, expected_bins)


def test_mode_isolation_disabled_in_eval(tmp_path):
    data_dir = _make_multiasay_data(tmp_path / "d")
    seqs_bed = dataset.read_seqs_bed(data_dir / "sequences.bed")
    tss_bed = _write_tss_bed(
        tmp_path / "tss.bed",
        [(r.chrom, int(r.start) + 500, "+") for r in seqs_bed.itertuples(index=False)],
    )
    pd_obj = promoter_dropout.PromoterDropout.from_bed(
        tss_bed, p_gene=1.0, radius_bp=200, fill="N", seed=1
    )
    ds_eval_base = dataset.SeqDataset(str(data_dir), "valid", mode="eval", fold=0)
    ds_eval_pd = dataset.SeqDataset(
        str(data_dir), "valid", mode="eval", fold=0, promoter_dropout=pd_obj
    )
    for i in range(len(ds_eval_base)):
        a, b = ds_eval_base[i], ds_eval_pd[i]
        assert b.prom_mask_bins is None
        assert torch.equal(a.sequence, b.sequence)
        assert torch.equal(a.coverage_targets, b.coverage_targets)


# -- 2. Assay-selective gradient test (PoissonTreeLoss + QmapCrossTrackLoss) ------


@pytest.mark.parametrize("qmap_form", ["proj", "mse", "dot", "mn"])
def test_assay_selective_zero_gradient_on_masked_promoter_bins(tmp_path, qmap_form):
    data_dir = _make_multiasay_data(
        tmp_path / "d", seq_len=1024, pool_width=32, tracks_per_assay=4, with_hist=True
    )
    ds = dataset.SeqDataset(str(data_dir), "train", mode="train", fold=0)
    # 6 assays x 4 tracks = 24 tracks; mask dnase, atac, chip, cage (first 16); keep rna, rna3 (last 8)
    mask_groups = ["dnase", "atac", "chip", "cage"]
    tm_np = promoter_dropout.masked_track_mask(
        ds.targets_df, mask_groups, strand_pair=ds.strand_pair
    )
    masked_tracks = torch.from_numpy(tm_np > 0)
    rna_tracks = ~masked_tracks
    assert masked_tracks.sum() == 16 and rna_tracks.sum() == 8

    B, T, L = 2, ds.num_targets, ds.target_length
    g = torch.Generator().manual_seed(42)
    y = torch.rand(B, T, L, generator=g) * 3.0 + 0.2
    yp = (torch.rand(B, T, L, generator=g) * 3.0 + 0.2).requires_grad_()

    prom_mask = torch.zeros(B, L, dtype=torch.bool)
    prom_mask[0, 5:15] = True
    prom_mask[1, 20:28] = True

    pd_mask = science.PromoterDropoutLossMask(
        track_mask=[torch.from_numpy(tm_np)], mask_qmap=True
    )
    dummy_bd = dataset.BatchData(sequence=torch.zeros(B, 4, 1), prom_mask_bins=prom_mask)
    bin_w, qmap_bin_w = science.apply_promoter_dropout_mask(
        pd_mask, 0, dummy_bd, None, "cpu"
    )

    tree_fn = metrics.PoissonTreeLoss(**E022_LOSS)
    qmap_fn = metrics.QmapCrossTrackLoss(
        ds.targets_df,
        ds.target_hist,
        weight_range=10,
        weight_exp=8,
        group_min=4,
        form=qmap_form,
    )

    terms = science.compute_loss(
        ModelOutput(coverage=yp),
        y,
        None,
        None,
        torch.tensor(1.0),
        loss_fn=tree_fn,
        target_weights_cov=None,
        bin_weights=bin_w,
        qmap_fn=qmap_fn,
        qmap_weight=0.1,
        qmap_bin_weights=qmap_bin_w,
        device="cpu",
    )
    (grad,) = torch.autograd.grad(terms.loss, yp)
    assert torch.isfinite(grad).all()

    # Masked chromatin/CAGE tracks on masked promoter bins: STRICTLY 0 gradient
    for b in range(B):
        mb = prom_mask[b]
        assert (grad[b, masked_tracks][:, mb] == 0).all()
        # Unmasked bins on chromatin/CAGE tracks: non-zero gradient
        assert grad[b, masked_tracks][:, ~mb].abs().max() > 0
        # RNA & RNA3' tracks: active BOTH inside and outside masked promoter bins!
        assert grad[b, rna_tracks][:, mb].abs().max() > 0
        assert grad[b, rna_tracks][:, ~mb].abs().max() > 0


def test_rna_loss_backprops_into_unmasked_flanking_dna(tmp_path):
    """When a promoter is N-masked and chromatin loss is zeroed there, RNA exon loss
    still flows gradient cleanly into unmasked flanking DNA outside the mask."""
    data_dir = _make_multiasay_data(
        tmp_path / "d", seq_len=1024, pool_width=32, tracks_per_assay=2
    )
    ds = dataset.SeqDataset(str(data_dir), "train", mode="train", fold=0)
    B, T, L = 1, ds.num_targets, ds.target_length
    L_bp = ds.seq_length

    # Wide-RF linear conv from DNA -> (T, L) so distal flanking bases influence masked bins
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(4, T, kernel_size=257, stride=32, padding=128)
    x = torch.randn(B, 4, L_bp)
    # Zero out promoter interval [320, 640) = bins [10, 20)
    x[:, :, 320:640] = 0.0
    x.requires_grad_(True)

    y = torch.rand(B, T, L) * 3.0 + 0.2
    yp = torch.nn.functional.softplus(conv(x))
    prom_mask = torch.zeros(B, L, dtype=torch.bool)
    prom_mask[:, 10:20] = True

    tm_np = promoter_dropout.masked_track_mask(
        ds.targets_df, ["dnase", "atac", "chip", "cage"], strand_pair=ds.strand_pair
    )
    # Zero out all bins OUTSIDE [10, 20) too so ONLY the masked promoter window could drive grads;
    # chromatin has 0 gradient everywhere, while RNA inside [10, 20) drives gradients into flanking DNA!
    only_prom = torch.zeros(B, T, L)
    only_prom[:, tm_np == 0, 10:20] = 1.0  # RNA/RNA3' inside [10, 20) only

    loss = metrics.PoissonTreeLoss(**E022_LOSS)(yp, y, bin_weights=only_prom)
    (gx,) = torch.autograd.grad(loss, x)
    # Unmasked flanking bases [200:320) and [640:760) receive non-zero gradient from RNA targets
    assert gx[:, :, 200:320].abs().max() > 0
    assert gx[:, :, 640:760].abs().max() > 0


def test_all_masked_edge_case_no_nan(tmp_path):
    data_dir = _make_multiasay_data(
        tmp_path / "d", seq_len=512, pool_width=32, tracks_per_assay=4, with_hist=True
    )
    ds = dataset.SeqDataset(str(data_dir), "train", mode="train", fold=0)
    B, T, L = 2, ds.num_targets, ds.target_length
    y = torch.rand(B, T, L) + 0.1
    yp = (torch.rand(B, T, L) + 0.1).requires_grad_()
    bw = torch.zeros(B, T, L)
    loss_tree = metrics.PoissonTreeLoss(**E022_LOSS)(yp, y, bin_weights=bw)
    loss_qmap = metrics.QmapCrossTrackLoss(
        ds.targets_df, ds.target_hist, 10, 8, group_min=4, form="proj"
    )(yp, y, bin_weights=bw)
    total = loss_tree + 0.05 * loss_qmap
    (grad,) = torch.autograd.grad(total, yp)
    assert torch.isfinite(total)
    assert torch.equal(grad, torch.zeros_like(grad))


# -- 3. p_gene=0 bit-identical parity + multi-dataset isolation + resume ----------


def test_p_gene_zero_bit_identical_in_hound_train_pl(tmp_path):
    d0 = _make_multiasay_data(
        tmp_path / "hg38", seq_len=512, pool_width=32, tracks_per_assay=4, with_hist=True, seed=1
    )
    d1 = _make_multiasay_data(
        tmp_path / "mm10", seq_len=512, pool_width=32, tracks_per_assay=4, with_hist=True, seed=2
    )
    seqs0 = dataset.read_seqs_bed(d0 / "sequences.bed")
    tss_bed = _write_tss_bed(
        tmp_path / "tss.bed",
        [(r.chrom, int(r.start) + 256, "+") for r in seqs0.itertuples(index=False)],
    )

    p_ref = _tiny_e022_params([24, 24], seq_len=512, epochs=2, qmap_weight=[0.05, 0.03])
    p_zero = _tiny_e022_params(
        [24, 24],
        seq_len=512,
        epochs=2,
        qmap_weight=[0.05, 0.03],
        promoter_dropout_cfg={
            "tss_bed": str(tss_bed),
            "dataset": 0,
            "p_gene": 0.0,
            "radius_bp": 128,
            "fill": "N",
            "mask_loss_groups": ["dnase", "atac", "chip", "cage"],
        },
    )
    (tmp_path / "p_ref.json").write_text(json.dumps(p_ref))
    (tmp_path / "p_zero.json").write_text(json.dumps(p_zero))

    m_ref = hound_train_pl.main(
        [
            "-o",
            str(tmp_path / "out_ref"),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            str(tmp_path / "p_ref.json"),
            str(d0),
            str(d1),
        ]
    )
    m_zero = hound_train_pl.main(
        [
            "-o",
            str(tmp_path / "out_zero"),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            str(tmp_path / "p_zero.json"),
            str(d0),
            str(d1),
        ]
    )

    for k, v in m_ref.model.state_dict().items():
        assert torch.equal(v, m_zero.model.state_dict()[k]), f"param {k} diverged"
    assert (tmp_path / "out_ref/metrics.tsv").read_text() == (
        tmp_path / "out_zero/metrics.tsv"
    ).read_text()


def test_deterministic_seeding_workers_and_phase_resume(tmp_path):
    """Verify (a) worker-count invariance (0 vs 2 persistent workers), (b) mm10 untouched,
    (c) seamless stop-at-ep2 -> resume-to-ep4 bit-identical to uninterrupted 4-epoch run."""
    d0 = _make_multiasay_data(
        tmp_path / "hg38", seq_len=512, pool_width=32, tracks_per_assay=4, with_hist=True, seed=10
    )
    d1 = _make_multiasay_data(
        tmp_path / "mm10", seq_len=512, pool_width=32, tracks_per_assay=4, with_hist=True, seed=20
    )
    seqs0 = dataset.read_seqs_bed(d0 / "sequences.bed")
    tss_bed = _write_tss_bed(
        tmp_path / "tss.bed",
        [(r.chrom, int(r.start) + 256, "+") for r in seqs0.itertuples(index=False)],
    )
    pd_cfg = {
        "tss_bed": str(tss_bed),
        "dataset": 0,
        "p_gene": 0.50,
        "radius_bp": 96,
        "fill": "N",
        "mask_loss_groups": ["dnase", "atac", "chip", "cage"],
    }

    # Uninterrupted 4 epochs, num_workers=0
    p_full = _tiny_e022_params(
        [24, 24],
        seq_len=512,
        epochs=4,
        qmap_weight=[0.05, 0.03],
        promoter_dropout_cfg=pd_cfg,
        num_workers=0,
    )
    (tmp_path / "p_full.json").write_text(json.dumps(p_full))
    m_full = hound_train_pl.main(
        [
            "-o",
            str(tmp_path / "out_full"),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            str(tmp_path / "p_full.json"),
            str(d0),
            str(d1),
        ]
    )
    # Verify mm10 (ds 1) and both eval datasets have promoter_dropout=None
    assert m_full.train_data[0].promoter_dropout is not None
    assert m_full.train_data[1].promoter_dropout is None
    assert m_full.eval_data[0].promoter_dropout is None
    assert m_full.eval_data[1].promoter_dropout is None
    assert (tmp_path / "out_full/promoter_dropout_setup.json").exists()

    # Worker invariance: num_workers=2 (persistent_workers=True) matches num_workers=0 bit-for-bit!
    p_w2 = _tiny_e022_params(
        [24, 24],
        seq_len=512,
        epochs=4,
        qmap_weight=[0.05, 0.03],
        promoter_dropout_cfg=pd_cfg,
        num_workers=2,
    )
    (tmp_path / "p_w2.json").write_text(json.dumps(p_w2))
    m_w2 = hound_train_pl.main(
        [
            "-o",
            str(tmp_path / "out_w2"),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            str(tmp_path / "p_w2.json"),
            str(d0),
            str(d1),
        ]
    )
    for k, v in m_full.model.state_dict().items():
        assert torch.equal(v, m_w2.model.state_dict()[k]), f"worker mismatch on {k}"

    # Phase A (2 epochs) -> Phase B (resume to 4 epochs) matches uninterrupted 4-epoch run bit-for-bit!
    p_phase_a = _tiny_e022_params(
        [24, 24],
        seq_len=512,
        epochs=2,
        qmap_weight=[0.05, 0.03],
        promoter_dropout_cfg=pd_cfg,
        num_workers=0,
    )
    (tmp_path / "p_phase_a.json").write_text(json.dumps(p_phase_a))
    hound_train_pl.main(
        [
            "-o",
            str(tmp_path / "out_resume"),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            str(tmp_path / "p_phase_a.json"),
            str(d0),
            str(d1),
        ]
    )
    m_resumed = hound_train_pl.main(
        [
            "-o",
            str(tmp_path / "out_resume"),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            str(tmp_path / "p_full.json"),
            str(d0),
            str(d1),
        ]
    )
    for k, v in m_full.model.state_dict().items():
        assert torch.equal(v, m_resumed.model.state_dict()[k]), f"resume mismatch on {k}"
    assert (tmp_path / "out_full/metrics.tsv").read_text() == (
        tmp_path / "out_resume/metrics.tsv"
    ).read_text()


def test_epoch_variation_and_empirical_rate(tmp_path):
    """Per-gene Bernoulli draws vary across epochs with empirical rate ~ p_gene."""
    tss_bed = _write_tss_bed(
        tmp_path / "tss.bed", [("chr1", 10000 + 2000 * i, "+") for i in range(10)]
    )
    pd_obj = promoter_dropout.PromoterDropout.from_bed(
        tss_bed, p_gene=0.30, radius_bp=100, fill="N", seed=42
    )
    seq = np.zeros(30000, dtype=np.uint8)
    masks = []
    for ep in range(200):
        _, mb = pd_obj.apply(
            seq,
            chrom="chr1",
            seq_start=9000,
            seq_length=30000,
            bin_start=9000,
            target_length=30000 // 32,
            pool_width=32,
            seq_depth=4,
            shift=0,
            seq_index=5,
            epoch=ep,
        )
        masks.append(mb)
    # Must vary across epochs
    assert any(not np.array_equal(masks[0], m) for m in masks[1:10])
    # Each gene covers ~7 bins out of 937; average masked fraction ~ 10 * 200 / 30000 * 0.30 = 0.02
    emp = np.mean([m.mean() for m in masks])
    assert 0.015 < emp < 0.030


def test_config_validation_errors(tmp_path):
    tss_bed = _write_tss_bed(tmp_path / "tss.bed", [("chr1", 500, "+")])
    with pytest.raises(ValueError, match="p_gene"):
        promoter_dropout.PromoterDropout.from_bed(tss_bed, p_gene=1.5)
    with pytest.raises(ValueError, match="radius_bp"):
        promoter_dropout.PromoterDropout.from_bed(tss_bed, p_gene=0.3, radius_bp=-1)
    with pytest.raises(ValueError, match="fill"):
        promoter_dropout.PromoterDropout.from_bed(tss_bed, p_gene=0.3, fill="shuffle")
    with pytest.raises(ValueError, match="dataset"):
        promoter_dropout.dropout_dataset({"tss_bed": str(tss_bed), "p_gene": 0.3}, 2)
    df = pd.DataFrame({"assay": ["rna", "dnase"], "strand_pair": [0, 1]})
    with pytest.raises(ValueError, match="unknown"):
        promoter_dropout.masked_track_mask(df, ["dnase", "bogus"])
