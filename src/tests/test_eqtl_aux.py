"""Tests for direct auxiliary L_margin eQTL loss & monitor (eqtl_aux + hound_train_pl)."""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from baskerville import dataset, dna, seqnn
from baskerville.dataset import SeqDataset
from baskerville.eqtl_aux import (
    EqtlAuxObjective,
    compute_margin_loss,
    trunk_grad_norm,
)
from tests.lightning_helpers import (
    OVERLAY_SKIP_REASON,
    params as pl_params,
    qmap_data,
    schedule_free,
    two_heads,
)
from tests.test_output_loss_weights import make_data, tiny_params

INV = "ACGT"
TT = {"t1": [0, 1], "t2": [2]}


def _has_pl() -> bool:
    try:
        import pytorch_lightning  # noqa: F401
        return True
    except ImportError:
        return False


def _build_toy_eqtl_inputs(tmp_path, data_dir, include_fold0: bool = False):
    """Build synthetic susie_pip90_pairs-schema TSV and exons BED on toy make_data (fold=0)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    train_ds = SeqDataset(str(data_dir), "train", mode="train", fold=0)
    valid_ds = SeqDataset(str(data_dir), "valid", mode="eval", fold=0)

    genes_rows = []
    pair_rows = []

    def add_pairs_from_ds(ds, tag_prefix: str, max_wins: int = 2):
        bed_all = ds.seqs_bed
        labels = bed_all["label"].astype(str)
        present = list(pd.unique(labels.iloc[ds.seq_indexes]))
        global_to_local = {int(g): int(li) for li, g in enumerate(ds.seq_indexes)}

        g_count = 0
        for sp in present:
            g_idx = bed_all.index[labels == sp].to_numpy(np.int64)
            for wi in range(min(max_wins, len(g_idx))):
                if g_count >= max_wins:
                    break
                g0 = int(g_idx[wi])
                li = global_to_local[g0]
                row = bed_all.iloc[g0]
                chrom, start, end = str(row["chrom"]), int(row["start"]), int(row["end"])
                x = ds[(li, 0, False)].sequence if ds.mode == "train" else ds[li].sequence

                # Exons comfortably inside central_bounds (min_context=256 on 2048 bp window -> [256, 1792))
                gid = f"ENSG_{tag_prefix}_{sp}_{g_count}"
                g_count += 1
                genes_rows.append((chrom, start + 512, start + 640, f"{gid}.1", ".", "+"))
                genes_rows.append((chrom, start + 896, start + 1024, f"{gid}.1", ".", "+"))

                # Variant 1: stored is REF (within tiny ConvTower receptive field of exon [512, 640))
                off1 = 530
                b1 = int(np.flatnonzero(x[:, off1].numpy())[0])
                ref1, alt1 = INV[b1], INV[(b1 + 1) % 4]
                pos1 = start + off1 + 1
                pair_rows.append(
                    dict(
                        snp=f"{chrom}_{pos1}_{ref1}_{alt1}_b38",
                        gene=gid,
                        chrom=chrom,
                        pos=pos1,
                        ref=ref1,
                        alt=alt1,
                        afc_mean=0.8,
                        mixed_afc_sign=False,
                        tissues="t1,t2",
                        split=sp,
                        window=wi,
                    )
                )
                # Variant 2: stored is ALT (within tiny ConvTower receptive field of exon [896, 1024))
                off2 = 910
                b2 = int(np.flatnonzero(x[:, off2].numpy())[0])
                alt2, ref2 = INV[b2], INV[(b2 + 2) % 4]
                pos2 = start + off2 + 1
                pair_rows.append(
                    dict(
                        snp=f"{chrom}_{pos2}_{ref2}_{alt2}_b38",
                        gene=gid,
                        chrom=chrom,
                        pos=pos2,
                        ref=ref2,
                        alt=alt2,
                        afc_mean=-0.6,
                        mixed_afc_sign=False,
                        tissues="t1",
                        split=sp,
                        window=wi,
                    )
                )
                # Variant 3 (train only): allele mismatch + mixed_afc_sign rows
                if tag_prefix == "tr" and g_count == 1:
                    off3 = 1100
                    b3 = int(np.flatnonzero(x[:, off3].numpy())[0])
                    ref3, alt3 = INV[(b3 + 1) % 4], INV[(b3 + 2) % 4]
                    pos3 = start + off3 + 1
                    pair_rows.append(
                        dict(
                            snp=f"{chrom}_{pos3}_{ref3}_{alt3}_b38",
                            gene=gid,
                            chrom=chrom,
                            pos=pos3,
                            ref=ref3,
                            alt=alt3,
                            afc_mean=0.5,
                            mixed_afc_sign=False,
                            tissues="t1",
                            split=sp,
                            window=wi,
                        )
                    )
                    pair_rows.append(
                        dict(
                            snp=f"{chrom}_{pos1}_{ref1}_{alt1}_b38",
                            gene=gid,
                            chrom=chrom,
                            pos=pos1,
                            ref=ref1,
                            alt=alt1,
                            afc_mean=0.1,
                            mixed_afc_sign=True,
                            tissues="t1",
                            split=sp,
                            window=wi,
                        )
                    )

    add_pairs_from_ds(train_ds, "tr", max_wins=2)
    add_pairs_from_ds(valid_ds, "va", max_wins=1)

    if include_fold0:
        r0 = dict(pair_rows[0])
        r0["split"] = "fold0"
        pair_rows.append(r0)

    genes_bed = tmp_path / "genes.bed"
    pd.DataFrame(genes_rows).to_csv(genes_bed, sep="\t", header=False, index=False)
    pairs_tsv = tmp_path / "pairs.tsv"
    pd.DataFrame(pair_rows).to_csv(pairs_tsv, sep="\t", index=False)

    tr_splits = sorted(
        set(train_ds.seqs_bed.iloc[train_ds.seq_indexes]["label"].astype(str).unique())
    )
    va_splits = sorted(
        set(valid_ds.seqs_bed.iloc[valid_ds.seq_indexes]["label"].astype(str).unique())
    )
    return train_ds, valid_ds, pairs_tsv, genes_bed, tr_splits, va_splits


def test_hygiene_rejects_fold0_and_overlap(tmp_path):
    data_dir = make_data(tmp_path / "data")
    train_ds, valid_ds, pairs_bad, genes_bed, tr_sp, va_sp = _build_toy_eqtl_inputs(
        tmp_path, data_dir, include_fold0=True
    )
    cfg = dict(
        pairs_tsv=str(pairs_bad),
        genes_bed=str(genes_bed),
        train_splits=tr_sp,
        valid_splits=va_sp,
        forbidden_splits=["fold0"],
        min_context_bp=256,
    )
    with pytest.raises(ValueError, match="HYGIENE VIOLATION"):
        EqtlAuxObjective(train_ds, valid_ds, cfg, tissue_tracks=TT)

    # Also refuse overlapping train_splits and valid_splits
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir(parents=True, exist_ok=True)
    train_ds, valid_ds, pairs_ok, genes_ok, tr_sp, va_sp = _build_toy_eqtl_inputs(
        ok_dir, data_dir, include_fold0=False
    )
    cfg_overlap = dict(
        pairs_tsv=str(pairs_ok),
        genes_bed=str(genes_ok),
        train_splits=tr_sp + va_sp,
        valid_splits=va_sp,
        forbidden_splits=["fold0"],
        min_context_bp=256,
    )
    with pytest.raises(ValueError, match="Hygiene violation"):
        EqtlAuxObjective(train_ds, valid_ds, cfg_overlap, tissue_tracks=TT)


def test_margin_loss_regions_and_gradients():
    s = torch.tensor([-0.10, -0.02, 0.0, 0.005, 0.02], dtype=torch.float64, requires_grad=True)
    sgn = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    loss = compute_margin_loss(s, sgn, margin=0.01, clip_max=0.05)
    expected = torch.tensor([0.05, 0.03, 0.01, 0.005, 0.0], dtype=torch.float64)
    assert torch.allclose(loss, expected, atol=1e-12)
    loss.sum().backward()
    # Active entries (-0.02, 0.0, 0.005) have grad = -1; saturated entries (-0.10, 0.02) have grad = 0
    expected_grad = torch.tensor([0.0, -1.0, -1.0, -1.0, 0.0], dtype=torch.float64)
    assert torch.allclose(s.grad, expected_grad, atol=1e-12)


def test_scores_gradients_bn_preservation_and_fd(tmp_path):
    data_dir = make_data(tmp_path / "data")
    # Add non-trivial sum_stat + clip_soft so untransform_preds parity is exercised thoroughly
    tdf_disk = pd.read_csv(data_dir / "targets.txt", sep="\t", index_col=0)
    tdf_disk["sum_stat"] = ["sum_sqrt", "sum_exp75", "sum", "sum_sqrt"][: len(tdf_disk)]
    tdf_disk["clip_soft"] = [5.0, 4.0, np.nan, 5.0][: len(tdf_disk)]
    tdf_disk.to_csv(data_dir / "targets.txt", sep="\t")
    train_ds, valid_ds, pairs_tsv, genes_bed, tr_sp, va_sp = _build_toy_eqtl_inputs(
        tmp_path, data_dir, include_fold0=False
    )
    cfg = dict(
        pairs_tsv=str(pairs_tsv),
        genes_bed=str(genes_bed),
        train_splits=tr_sp,
        valid_splits=va_sp,
        forbidden_splits=["fold0"],
        min_context_bp=256,
        pairs_per_step=4,
        microbatch_units=1,
        margin=0.01,
        clip_max=0.05,
        **{"lambda": 2.0},
        rc=True,
        strict_fp32=True,
        seed=7,
    )
    aux = EqtlAuxObjective(train_ds, valid_ds, cfg, device="cpu", tissue_tracks=TT)
    assert aux.train_counts["pairs"] == 4
    assert aux.train_counts["allele_mismatch_pairs"] == 1
    assert aux.train_counts["stored_is_alt_units"] == 2
    assert aux.valid_counts["pairs"] == 2

    # Build tiny SeqNN model (with BatchNorm!)
    torch.manual_seed(42)
    p = tiny_params(epochs=1)
    model = seqnn.SeqNN(p["model"]).model
    model.train()

    # Record BN running stats before backward_step
    bn_before = {
        k: v.clone()
        for k, v in model.named_buffers()
        if "running_" in k or "num_batches_tracked" in k
    }

    # Verify evaluate_units matches independent full-tensor RC + untransform_preds reference
    st_val, df_val = aux.evaluate_units(
        model, valid_ds, aux.valid_units, return_rows=True
    )
    assert model.training  # restored!
    sp_idx = valid_ds.strand_pair
    tdf = valid_ds.targets_df
    model.eval()
    with torch.no_grad():
        for row_i, u in enumerate(aux.valid_units):
            x_ref, x_alt = aux._ref_alt_seqs(valid_ds, u)
            y_ref_f = model(x_ref[None].float(), 0).coverage.float()[0]
            y_ref_r = torch.flip(
                model(dna.torch_rc(x_ref[None].float()), 0).coverage.float()[0], [1]
            )[sp_idx]
            y_alt_f = model(x_alt[None].float(), 0).coverage.float()[0]
            y_alt_r = torch.flip(
                model(dna.torch_rc(x_alt[None].float()), 0).coverage.float()[0], [1]
            )[sp_idx]
            y_ref = 0.5 * (y_ref_f + y_ref_r)
            y_alt = 0.5 * (y_alt_f + y_alt_r)
            u_ref = dataset.untransform_preds(y_ref.clone(), tdf, unscale=False).double()
            u_alt = dataset.untransform_preds(y_alt.clone(), tdf, unscale=False).double()
            for pair in u.pairs:
                bins = pair.exon_bins
                t_scores = []
                # Recover tissue track groups for this pair
                # Verify against pair.track_indices/weights directly
                r_vals = torch.log2(torch.clamp(u_ref[pair.track_indices][:, bins].sum(1), min=0.0) + 1.0)
                a_vals = torch.log2(torch.clamp(u_alt[pair.track_indices][:, bins].sum(1), min=0.0) + 1.0)
                ref_sc = float(((a_vals - r_vals) * torch.as_tensor(pair.track_weights)).sum().item())
                got_sc = float(
                    df_val[(df_val["snp"] == pair.snp) & (df_val["gene"] == pair.gene)]["s_hat"].iloc[0]
                )
                assert math.isclose(got_sc, ref_sc, rel_tol=1e-5, abs_tol=1e-6)

    # Verify microbatch_units=1 vs microbatch_units=2 produce identical gradients
    model.train()
    units = list(aux.train_units)
    model.zero_grad()
    aux.microbatch_units = 1
    aux.backward_step(model, units=units, lam=2.0)
    assert model.training  # restored!
    g1 = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    assert trunk_grad_norm(model) > 0.0

    # BN running stats must be untouched by eval-mode backward_step
    for k, v in model.named_buffers():
        if k in bn_before:
            assert torch.equal(v, bn_before[k]), f"BN buffer {k} mutated!"

    model.zero_grad()
    aux.microbatch_units = 2
    aux.backward_step(model, units=units, lam=2.0)
    g2 = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    for a, b in zip(g1, g2):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)

    # Central finite-difference check on one random direction in trunk parameters
    params_t = [p for n, p in model.named_parameters() if n.startswith("trunk.") and p.grad is not None]
    g_flat = torch.cat([p.grad.detach().double().reshape(-1) for p in params_t])
    rng = torch.Generator().manual_seed(123)
    direction = torch.randn(g_flat.shape, generator=rng, dtype=torch.float64)
    direction = direction / direction.norm()
    analytic_dd = float((g_flat @ direction).item())

    def eval_scaled_loss(eps_val: float) -> float:
        saved = [p.detach().clone() for p in params_t]
        off = 0
        with torch.no_grad():
            for p in params_t:
                n = p.numel()
                p.add_((eps_val * direction[off : off + n]).view_as(p).to(p.dtype))
                off += n
        st = aux.evaluate_units(model, train_ds, units)
        with torch.no_grad():
            for p, s0 in zip(params_t, saved):
                p.copy_(s0)
        return 2.0 * st["l_margin"]

    eps = 1e-3
    fd_dd = (eval_scaled_loss(eps) - eval_scaled_loss(-eps)) / (2.0 * eps)
    assert math.isclose(analytic_dd, fd_dd, rel_tol=2e-2, abs_tol=1e-5), (
        f"FD mismatch: analytic={analytic_dd}, fd={fd_dd}"
    )


@pytest.mark.skipif(not _has_pl(), reason=OVERLAY_SKIP_REASON)
def test_hound_train_pl_eqtl_aux_end_to_end_and_resume(tmp_path, monkeypatch):
    """End-to-end 2-dataset E022-style (poisson_tree + qmap + schedule-free) training with eqtl_aux + exact resume."""
    from baskerville.scripts import hound_train_pl

    d0 = qmap_data(tmp_path / "d0")
    d1 = qmap_data(tmp_path / "d1")
    # Make targets_df on d0 have RNA:t1 / RNA:t2 with group="gtex" so default_tissue_tracks finds them
    tdf = pd.read_csv(d0 / "targets.txt", sep="\t", index_col=0)
    tdf["group"] = "gtex"
    tdf["description"] = ["RNA:t1", "RNA:t1", "RNA:t2", "RNA:t2"][: len(tdf)]
    tdf.to_csv(d0 / "targets.txt", sep="\t")

    _, _, pairs_tsv, genes_bed, tr_sp, va_sp = _build_toy_eqtl_inputs(
        tmp_path / "eqtl", d0, include_fold0=False
    )

    def make_params(lam: float, epochs: int = 2):
        p = two_heads(schedule_free(pl_params(epochs=epochs, seed=1), warmup=2))
        p["train"].pop("total_weight", None)
        p["train"]["loss"] = "poisson_tree"
        p["train"]["split_step"] = 0.09
        p["train"]["split_knee"] = 2
        p["train"]["qmap_form"] = "proj"
        p["train"]["qmap_weight"] = [0.057, 0.02772]
        p["train"]["spec_group_min"] = 2
        p["train"]["save_check_after_epoch"] = 0
        p["train"]["save_check_epoch_rate"] = 1
        p["train"]["eqtl_aux"] = {
            "pairs_tsv": str(pairs_tsv),
            "genes_bed": str(genes_bed),
            "dataset": 0,
            "lambda": lam,
            "margin": 0.05,
            "clip_max": 0.2,
            "every_n_steps": 1,
            "pairs_per_step": 2,
            "microbatch_units": 1,
            "eval_batch_seqs": 4,
            "train_eval_subset": 10,
            "eval_before_train": True,
            "rc": True,
            "strict_fp32": True,
            "min_context_bp": 256,
            "train_splits": tr_sp,
            "valid_splits": va_sp,
            "forbidden_splits": ["fold0"],
            "seed": 1,
        }
        return p

    # 1. Run lambda=0 vs lambda=5.0 -> weights must differ!
    out0 = tmp_path / "run_lam0"
    p0_file = tmp_path / "p0.json"
    p0_file.write_text(json.dumps(make_params(0.0, epochs=2)))
    hound_train_pl.main(
        ["--accelerator", "cpu", "--devices", "1", "--fold", "0", "-o", str(out0), str(p0_file), str(d0), str(d1)]
    )

    out1 = tmp_path / "run_lam5"
    p1_file = tmp_path / "p1.json"
    p1_file.write_text(json.dumps(make_params(5.0, epochs=2)))
    hound_train_pl.main(
        ["--accelerator", "cpu", "--devices", "1", "--fold", "0", "-o", str(out1), str(p1_file), str(d0), str(d1)]
    )

    assert (out1 / "eqtl_aux_setup.json").exists()
    assert (out1 / "eqtl_aux.tsv").exists()
    assert (out1 / "eqtl_aux_best.json").exists()
    assert (out1 / "model_best_eqtl.pth").exists()
    tsv1 = pd.read_csv(out1 / "eqtl_aux.tsv", sep="\t")
    assert list(tsv1["epoch"]) == [-1, 0, 1]
    assert (tsv1.loc[tsv1["epoch"] >= 0, "step_trunk_gn"] > 0).all()

    s0 = torch.load(out0 / "model_check1.pth", map_location="cpu", weights_only=True)
    s1 = torch.load(out1 / "model_check1.pth", map_location="cpu", weights_only=True)
    diffs = [float((s0[k].float() - s1[k].float()).abs().max()) for k in s0 if k.startswith("trunk.")]
    assert max(diffs) > 1e-4, "eqtl_aux with lambda=5.0 should move trunk weights vs lambda=0"

    # 2. Resume test: kill after 1 epoch save, then resume -> identical final weights and eqtl_aux.tsv!
    out_res = tmp_path / "run_resume"
    monkeypatch.setenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", "1")
    with pytest.raises(RuntimeError, match="stopped after save"):
        hound_train_pl.main(
            ["--accelerator", "cpu", "--devices", "1", "--fold", "0", "-o", str(out_res), str(p1_file), str(d0), str(d1)]
        )
    monkeypatch.delenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", raising=False)
    hound_train_pl.main(
        ["--accelerator", "cpu", "--devices", "1", "--fold", "0", "-o", str(out_res), str(p1_file), str(d0), str(d1)]
    )
    s_res = torch.load(out_res / "model_check1.pth", map_location="cpu", weights_only=True)
    for k in s1:
        assert torch.allclose(s1[k].float(), s_res[k].float(), atol=1e-6), f"Resume mismatch on {k}"
    tsv_res = pd.read_csv(out_res / "eqtl_aux.tsv", sep="\t")
    assert list(tsv_res["epoch"]) == [-1, 0, 1]
    assert np.allclose(tsv1["valid_l_margin"].to_numpy(), tsv_res["valid_l_margin"].to_numpy(), atol=1e-6)
