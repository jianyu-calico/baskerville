"""Unit tests for eqtl_explorer_losses (GeneExonLoss & OnlineEnsembleDistill)."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baskerville import dataset, eqtl_explorer_losses
from baskerville.types import BatchData


def _make_fake_dataset(tmp_path: Path):
    """Build a minimal SeqDataset-like object for fast CPU testing."""
    # 6 tracks: 2 gtex (unstranded), 2 encode-rna (stranded pair), 2 dnase (unstranded)
    tdf = pd.DataFrame(
        {
            "identifier": ["gtex1", "gtex2", "enc+", "enc-", "dnase1", "dnase2"],
            "group": ["gtex", "gtex", "encode-rna", "encode-rna", "dnase", "dnase"],
            "clip_soft": [384.0, 384.0, 384.0, 384.0, 32.0, 32.0],
            "sum_stat": ["sum_sqrt", "sum_sqrt", "sum_sqrt", "sum_sqrt", "mean", "mean"],
            "strand_pair": [0, 1, 3, 2, 4, 5],
        }
    )
    seqs_bed = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "start": [0, 10000, 20000],
            "end": [1024, 11024, 21024],
            "label": ["fold0", "fold2", "fold3"],
        }
    )
    genes_bed = tmp_path / "genes.bed"
    # Gene A in fold0 (must NOT be indexed!), Gene B (2 exons) & Gene C (1 exon) in fold2
    genes_bed.write_text(
        "\n".join(
            [
                "chr1\t100\t200\tENSG00000000001.1\t.\t+",
                "chr1\t10064\t10128\tENSG00000000002.1\t.\t+",
                "chr1\t10256\t10320\tENSG00000000002.1\t.\t+",
                "chr1\t10512\t10640\tENSG00000000003.1\t.\t-",
            ]
        )
        + "\n"
    )
    ds = types.SimpleNamespace(
        seqs_bed=seqs_bed,
        seq_indexes=np.array([1, 2], dtype=np.int64),  # ONLY fold2 & fold3!
        target_length=32,
        pool_width=32,
        bin_offset=0,
        data_crop_bp=0,
        targets_df=tdf,
        strand_pair=np.array([0, 1, 3, 2, 4, 5], dtype=np.int64),
    )
    return ds, str(genes_bed)


def test_gene_exon_loss_rc_symmetry_and_zero_fold0_leakage(tmp_path):
    ds, genes_bed = _make_fake_dataset(tmp_path)
    idx = eqtl_explorer_losses.GeneExonIndex(
        ds, genes_bed=genes_bed, rna_groups=("gtex", "encode-rna"), device="cpu"
    )

    # Zero leakage: fold0 window (seq_idx=0) MUST NOT be indexed
    assert 0 not in idx.window_exons
    assert 1 in idx.window_exons  # fold2 has 2 genes
    assert 2 not in idx.window_exons  # fold3 has 0 genes
    assert idx.num_total_genes == 2

    # Check exact parity against dataset.untransform_preds
    torch.manual_seed(0)
    y_fwd = torch.rand(6, 32) * 5.0
    yh_fwd = (torch.rand(6, 32) * 5.0).requires_grad_(True)

    e_idx = idx.gene_log2_expr(y_fwd, seq_idx=1, is_rc=False)
    # Gene B exons: [10064, 10128) -> bins [2, 3], [10256, 10320) -> bins [8, 9]
    y_un = dataset.untransform_preds(y_fwd[:4].clone(), ds.targets_df.iloc[:4])
    ref_gB = torch.log2(y_un[:, [2, 3, 8, 9]].sum(dim=1) + 1.0).float()
    assert torch.allclose(e_idx[:, 0], ref_gB, atol=1e-5)

    # Check exact RC symmetry (with strand_pair + bin flip as in SeqDataset)
    sp = torch.tensor(ds.strand_pair, dtype=torch.long)
    y_rc = torch.flip(y_fwd[sp], [1])
    yh_rc = torch.flip(yh_fwd.detach()[sp], [1]).requires_grad_(True)

    loss_fn = eqtl_explorer_losses.GeneExonLoss(idx, lam=0.025, spec_weight=2.0)
    l_fwd, ng_fwd = loss_fn(
        yh_fwd.unsqueeze(0),
        y_fwd.unsqueeze(0),
        torch.tensor([1]),
        torch.tensor([False]),
    )
    l_rc, ng_rc = loss_fn(
        yh_rc.unsqueeze(0),
        y_rc.unsqueeze(0),
        torch.tensor([1]),
        torch.tensor([True]),
    )
    assert ng_fwd == 2 and ng_rc == 2
    assert torch.allclose(l_fwd, l_rc, atol=1e-5), f"RC mismatch: {l_fwd} vs {l_rc}"

    # Verify finite gradients
    l_fwd.backward()
    assert yh_fwd.grad is not None and torch.isfinite(yh_fwd.grad).all()
    assert yh_fwd.grad[:4].abs().sum() > 0
    assert yh_fwd.grad[4:].abs().sum() == 0  # dnase tracks untouched


def test_ism_delta_mutation_and_loss(tmp_path):
    ds, genes_bed = _make_fake_dataset(tmp_path)
    idx = eqtl_explorer_losses.GeneExonIndex(
        ds, genes_bed=genes_bed, rna_groups=("gtex", "encode-rna"), device="cpu"
    )

    # Build lightweight OnlineEnsembleDistill without needing disk checkpoints
    ed = object.__new__(eqtl_explorer_losses.OnlineEnsembleDistill)
    ed.alpha = 0.5
    ed.device = torch.device("cpu")
    ed.mix_dtype = torch.float32
    ed.delta_enabled = True
    ed.delta_mut_bp = 6
    ed.delta_margin_bins = 2
    ed.delta_local_radius = 4
    ed.delta_gene_weight = 0.05
    ed.delta_cov_weight = 0.02
    ed.delta_gene_floor = 0.05
    ed.delta_cov_floor = 0.05
    ed.delta_max_ratio = 20.0
    ed.delta_gene_space = "log1p_native"
    ed.delta_peak_power = 2.0
    ed.pool_width = 32
    ed.crop_bp = 0
    ed.peak_track_idx = torch.tensor([4, 5], dtype=torch.long)

    # Random one-hot DNA sequence (B=2, 4, 1024)
    torch.manual_seed(42)
    bases = torch.randint(0, 4, (2, 1024))
    x = torch.zeros(2, 4, 1024, dtype=torch.float32)
    x.scatter_(1, bases.unsqueeze(1), 1.0)
    y_ens = torch.rand(2, 6, 32) * 3.0
    y_ens[:, 4:, 15] = 50.0  # strong active chromatin peak at bin 15

    x_mut, peak_bins = ed.sample_active_peak_mutations(x, y_ens)
    assert len(peak_bins) == 2
    # Exactly 6 bases mutated per window (12 one-hot entries flipped)
    for b in range(2):
        diffs = (x_mut[b] != x[b]).any(dim=0).sum().item()
        assert diffs == 6, f"Expected 6 mutated bases, got {diffs}"
        assert (x_mut[b].sum(dim=0) == 1.0).all()

    yh = (torch.rand(2, 6, 32) * 3.0).requires_grad_(True)
    yh_mut = (torch.rand(2, 6, 32) * 3.0).requires_grad_(True)
    y_ens_mut = y_ens + 0.1 * torch.randn_like(y_ens)
    y_ens_mut = y_ens_mut.clamp(min=0.0)

    total, dg, dc = ed.compute_delta_loss(
        yh,
        yh_mut,
        y_ens,
        y_ens_mut,
        peak_bins,
        idx,
        torch.tensor([1, 2]),
        torch.tensor([False, True]),
    )
    assert torch.isfinite(total) and total.item() > 0
    assert torch.isfinite(dg) and torch.isfinite(dc)
    total.backward()
    assert yh.grad is not None and torch.isfinite(yh.grad).all()
    assert yh_mut.grad is not None and torch.isfinite(yh_mut.grad).all()


def test_batchdata_collate_with_rc():
    b1 = BatchData(sequence=torch.zeros(4, 16), rc=torch.tensor(True))
    b2 = BatchData(sequence=torch.ones(4, 16), rc=torch.tensor(False))
    c = BatchData.collate([b1, b2])
    assert c.rc is not None and c.rc.tolist() == [True, False]
    # Backward compatibility when rc is None
    b3 = BatchData(sequence=torch.zeros(4, 16))
    b4 = BatchData(sequence=torch.ones(4, 16))
    c2 = BatchData.collate([b3, b4])
    assert c2.rc is None


def test_real_gene_index_speed_and_end_to_end_teacher_isolation(tmp_path):
    """Verify OnlineEnsembleDistill loads a real saved tiny SeqNN checkpoint,
    keeps teacher weights frozen and excluded from student parameter tree."""
    from baskerville import seqnn

    tiny_model_params = {
        "seq_length": 1024,
        "act_func": "silu",
        "trunk": [
            {"name": "ConvDNA", "out_channels": 16, "kernel_size": 5, "pool_size": 4},
            {"name": "ConvTower", "in_channels": 16, "out_channels": 16, "kernel_size": 3, "pool_size": 2, "repeat": 3},
        ],
        "head_human": {"name": "Final", "in_channels": 16, "num_targets": 6},
    }
    t1 = seqnn.SeqNN(tiny_model_params)
    t2 = seqnn.SeqNN(tiny_model_params)
    p1 = tmp_path / "t1.pth"
    p2 = tmp_path / "t2.pth"
    torch.save(t1.model.state_dict(), p1)
    torch.save(t2.model.state_dict(), p2)

    ds, genes_bed = _make_fake_dataset(tmp_path)
    ed = eqtl_explorer_losses.OnlineEnsembleDistill(
        model_params=tiny_model_params,
        teacher_paths=[str(p1), str(p2)],
        alpha=0.5,
        device="cpu",
        mix_dtype=torch.float32,
        delta_cfg={"enabled": True, "mut_bp": 6, "margin_bins": 2, "pool_width": 32},
        targets_df=ds.targets_df,
    )
    assert len(ed.teachers) == 2
    for tm in ed.teachers:
        assert not tm.training
        assert all(not p.requires_grad for p in tm.parameters())

    torch.manual_seed(7)
    bases = torch.randint(0, 4, (2, 1024))
    x = torch.zeros(2, 4, 1024, dtype=torch.float32)
    x.scatter_(1, bases.unsqueeze(1), 1.0)
    y_ens = ed.predict_ensemble(x, di=0)
    assert y_ens.shape == (2, 6, 32)
    assert not y_ens.requires_grad

    # Verify ensemble mean equals manual average
    with torch.no_grad():
        m1 = t1.model.cpu().eval()(x, 0).coverage
        m2 = t2.model.cpu().eval()(x, 0).coverage
    assert torch.allclose(y_ens, 0.5 * (m1 + m2), atol=1e-5)

    # Verify mutation + delta backward through student
    student = seqnn.SeqNN(tiny_model_params).model.cpu().train()
    x_mut, pbins = ed.sample_active_peak_mutations(x, y_ens)
    y_ens_mut = ed.predict_ensemble(x_mut, di=0)
    yh = student(x, 0).coverage
    yh_mut = student(x_mut, 0).coverage
    idx = eqtl_explorer_losses.GeneExonIndex(
        ds, genes_bed=genes_bed, rna_groups=("gtex", "encode-rna"), device="cpu"
    )
    tot, dg, dc = ed.compute_delta_loss(
        yh, yh_mut, y_ens, y_ens_mut, pbins, idx, torch.tensor([1, 2]), torch.tensor([False, True])
    )
    tot.backward()
    grads = [p.grad for p in student.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_crn_zero_delta_with_dropout():
    """Verify Common Random Numbers (saved/restored RNG) eliminates stochastic
    dropout noise in finite differences yh(x_mut) - yh(x)."""
    net = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.Dropout(p=0.5),
        torch.nn.Linear(32, 8),
    ).train()
    x = torch.randn(4, 16)
    st = torch.get_rng_state()
    y1 = net(x)
    # Without CRN, dropout produces huge spurious difference
    y_no_crn = net(x)
    assert (y_no_crn - y1).abs().max().item() > 0.1
    # With CRN, identical input produces exact 0.0 difference
    torch.set_rng_state(st)
    y2 = net(x)
    assert (y2 - y1).abs().max().item() == 0.0


def test_gene_log1p_native_rc_symmetry_and_bounded_grad(tmp_path):
    ds, genes_bed = _make_fake_dataset(tmp_path)
    idx = eqtl_explorer_losses.GeneExonIndex(
        ds, genes_bed=genes_bed, rna_groups=("gtex", "encode-rna"), device="cpu"
    )
    torch.manual_seed(1)
    # Even at extreme clip_soft=384 values, gradient of log1p_native stays <= 1.0
    y_fwd = (torch.rand(6, 32) * 500.0).requires_grad_(True)
    e_fwd = idx.gene_log1p_native(y_fwd, seq_idx=1, is_rc=False)
    e_fwd.sum().backward()
    assert torch.isfinite(y_fwd.grad).all()
    assert y_fwd.grad.abs().max().item() <= 1.0

    sp = torch.tensor(ds.strand_pair, dtype=torch.long)
    y_rc = torch.flip(y_fwd.detach()[sp], [1])
    e_rc = idx.gene_log1p_native(y_rc, seq_idx=1, is_rc=True)
    assert torch.allclose(e_fwd.detach()[sp[:4]], e_rc, atol=1e-5)



