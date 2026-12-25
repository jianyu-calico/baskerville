"""Comprehensive CPU unit & integration tests for Stage 3B online Assay-Split Dual-Steered
Annotation-Input Meta-Weight-Net (`baskerville.dual_mwn_steering`).

Tests cover every mandatory guardrail:
  1. Zero fold0 / fold1 leakage assertions (cache, qmap, eQTL, batch_weights).
  2. Exact RC & shift feature alignment between SeqDataset.bin_labels and batch_weights.
  3. Exact 2-pass float64 MGS (u_cov, v_self) orthogonalization (|cos| <= 1e-6 in fp32) + EMA.
  4. Strict Assay-Split Routing isolation (changing s_qmap NEVER changes ChIP weights;
     changing s_eqtl NEVER changes non-ChIP weights -> exact 0.0 difference).
  5. Stabilization invariants: per-assay mean(w) = 1.0, lowmap = 0.10, mm10 unweighted, warmup.
  6. Exact parity of batched agree/disagree `compute_eqtl_batched_grads` vs naive per-pair loop.
  7. End-to-end `hound_train_pl` run with Schedule-Free AdamW verifying opt.eval()/opt.train()
     restoration, mwn_log.tsv/mwn_weights_ep*.tsv logging, save_epochs, and last.ckpt resume.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import zarr

from baskerville import dataset, dna
from baskerville.dual_mwn_steering import (
    ASSAY_NAMES,
    BIN8_CLASSES,
    AssaySplitAnnotMWN,
    DualMWNConfig,
    DualMWNSteering,
    SingleAnnotMWN,
    apply_corpus_stabilization,
    compute_eqtl_batched_grads,
    compute_sparse_adjoint_and_val,
    cos_f64,
    fit_assay_split_mwn,
    fit_single_mwn,
    project_orth_f64,
    stabilize_weights,
)
from baskerville.types import BatchData, ModelOutput


# -- 1. Orthogonalization & EMA tests ---------------------------------------------


def test_project_orth_f64_strict_tolerance():
    torch.manual_seed(0)
    D = 50_000
    u_cov = torch.randn(D)
    # Highly correlated v_self (cos ~ 0.98 with u_cov) and v_raw (cos ~ 0.99 with span)
    v_self = 5.0 * u_cov + torch.randn(D)
    v_raw = 10.0 * u_cov - 7.0 * v_self + 0.05 * torch.randn(D)

    v_clean, abs_cos = project_orth_f64(v_raw, [u_cov, v_self], max_cos_tol=1e-6)
    assert v_clean.dtype == torch.float32
    assert abs(float(v_clean.norm()) - 1.0) < 1e-6
    assert abs(cos_f64(v_clean, u_cov)) <= 1e-6
    assert abs(cos_f64(v_clean, v_self)) <= 1e-6
    assert max(abs_cos) <= 1e-6

    # EMA blend re-orthogonalization
    v_prev = torch.randn(D)
    v_prev, _ = project_orth_f64(v_prev, [u_cov, v_self], max_cos_tol=1e-6)
    v_blend = 0.70 * v_prev + 0.30 * v_clean
    v_ema, ema_cos = project_orth_f64(v_blend, [u_cov, v_self], max_cos_tol=1e-6)
    assert abs(cos_f64(v_ema, u_cov)) <= 1e-6
    assert abs(cos_f64(v_ema, v_self)) <= 1e-6
    assert max(ema_cos) <= 1e-6


# -- 2. Assay-split strict isolation & stabilization tests ------------------------


def test_assay_split_strict_routing_and_stabilization():
    torch.manual_seed(7)
    N, F, G = 4096, 18, 17
    # Exact E022 17-group -> 6-assay mapping (8 chip groups, 9 non-chip groups)
    # ASSAY_NAMES = ("rna", "rna3", "cage", "dnase", "atac", "chip")
    g2a = np.array([5, 5, 5, 5, 5, 5, 5, 5, 1, 2, 4, 3, 0, 2, 0, 0, 1], dtype=np.int64)
    gcounts = np.array([16, 32, 16, 24, 24, 24, 8, 16, 48, 36, 48, 90, 79, 88, 55, 64, 100], dtype=np.int64)
    chip_idx = np.flatnonzero(g2a == 5)
    nonchip_idx = np.flatnonzero(g2a != 5)
    assert len(chip_idx) == 8 and len(nonchip_idx) == 9

    x = torch.randn(N, F)
    non_lowmap = torch.ones(N, dtype=torch.bool)
    non_lowmap[:200] = False  # ~5% lowmap
    s_qmap = torch.randn(N, G)
    s_eqtl = torch.randn(N, G)

    g2a_t = torch.as_tensor(g2a, dtype=torch.long)
    gc_t = torch.as_tensor(gcounts, dtype=torch.float32)

    def _fit_and_eval(sq, se):
        torch.manual_seed(42)
        m = AssaySplitAnnotMWN(F, nonchip_idx, chip_idx, n_groups_total=G)
        fit_assay_split_mwn(m, x, non_lowmap, sq, se, g2a_t, gc_t, lambda_reg=0.20, steps=40, lr=5e-3)
        with torch.no_grad():
            z = m(x)
            w, _ = stabilize_weights(z, non_lowmap, g2a_t, gc_t, lowmap_val=0.10)
        return w

    w_base = _fit_and_eval(s_qmap, s_eqtl)
    # Wildly perturb s_qmap -> ChIP weights MUST be bit-for-bit identical!
    w_qpert = _fit_and_eval(-5.0 * s_qmap + 3.0 * torch.randn_like(s_qmap), s_eqtl)
    assert torch.equal(w_base[:, chip_idx], w_qpert[:, chip_idx]), "Changing s_qmap altered ChIP weights!"
    assert not torch.allclose(w_base[:, nonchip_idx], w_qpert[:, nonchip_idx]), "Non-ChIP weights didn't respond to s_qmap!"

    # Wildly perturb s_eqtl -> Non-ChIP weights MUST be bit-for-bit identical!
    w_epert = _fit_and_eval(s_qmap, -5.0 * s_eqtl + 3.0 * torch.randn_like(s_eqtl))
    assert torch.equal(w_base[:, nonchip_idx], w_epert[:, nonchip_idx]), "Changing s_eqtl altered non-ChIP weights!"
    assert not torch.allclose(w_base[:, chip_idx], w_epert[:, chip_idx]), "ChIP weights didn't respond to s_eqtl!"

    # Verify per-assay mean(w) = 1.0 on non-lowmap bins & strict lowmap = 0.10
    assert torch.allclose(w_base[~non_lowmap], torch.full_like(w_base[~non_lowmap], 0.10))
    for a in range(len(ASSAY_NAMES)):
        gm = g2a_t == a
        wa = non_lowmap.float().unsqueeze(1) * gc_t[gm].unsqueeze(0)
        mean_a = float((w_base[:, gm] * wa).sum() / wa.sum())
        assert abs(mean_a - 1.0) < 1e-5, f"Assay {ASSAY_NAMES[a]} mean(w)={mean_a} != 1.0"


# -- 3. Batched agree/disagree eQTL gradient parity test --------------------------


class _TinySeqModel(nn.Module):
    def __init__(self, n_targets: int = 8):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(4, 8, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.AvgPool1d(4),
            nn.Conv1d(8, 8, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Conv1d(8, n_targets, kernel_size=1)

    def forward(self, x):
        return torch.nn.functional.softplus(self.head(self.trunk(x)))


def test_batched_eqtl_grads_match_per_pair_exact():
    torch.manual_seed(123)
    T, L_seq, L_out = 8, 256, 64
    model = _TinySeqModel(T).float().eval()
    trunk_params = [p for n, p in model.named_parameters() if n.startswith("trunk.")]
    targets_df = pd.DataFrame({
        "identifier": [f"t{i}" for i in range(T)],
        "sum_stat": ["sum_sqrt"] * T,
        "clip_soft": [32.0] * T,
        "scale": [1.0] * T,
        "strand_pair": list(range(T)),
    })
    sp_np = np.array([1, 0, 3, 2, 5, 4, 7, 6], dtype=np.int64)
    sp_t = torch.as_tensor(sp_np, dtype=torch.long)

    # Create 10 synthetic pairs mixing rc=True/False, pos/neg aFC, active/inactive
    pair_items = []
    for k in range(10):
        idx = torch.randint(0, 4, (L_seq,))
        x_ref = torch.nn.functional.one_hot(idx, 4).T.float()
        x_alt = x_ref.clone()
        pos = 20 + 10 * k
        alt_b = (int(idx[pos]) + 1) % 4
        x_alt[:, pos] = 0.0
        x_alt[alt_b, pos] = 1.0
        pair_items.append({
            "x_ref": x_ref,
            "x_alt": x_alt,
            "use_rc": bool(k % 2 == 1),
            "ti_np": np.array([0, 2] if k % 3 == 0 else [4, 6], dtype=np.int64),
            "bi_np": np.arange(10, 25, dtype=np.int64),
            "w_np": np.array([0.5, 0.5], dtype=np.float32),
            "afc_mean": 0.5 if k % 2 == 0 else -0.4,
            "target_len": L_out,
        })

    # Choose a generous margin so several pairs are active and some inactive
    margin = 0.05
    v_eqtl_b, v_self_b, n_act_b, n_tot_b = compute_eqtl_batched_grads(
        model, trunk_params, pair_items, targets_df, sp_np, torch.device("cpu"),
        margin=margin, fwd_batch_pairs=3, bwd_batch_pairs=2,
    )

    # Independent naive per-pair reference
    n_trunk = sum(p.numel() for p in trunk_params)
    ref_eqtl = torch.zeros(n_trunk, dtype=torch.float64)
    ref_self = torch.zeros(n_trunk, dtype=torch.float64)
    n_act_ref = 0
    for it in pair_items:
        x1, x2 = it["x_ref"], it["x_alt"]
        if it["use_rc"]:
            xb = torch.stack([dna.torch_rc(x1[None])[0], dna.torch_rc(x2[None])[0]], dim=0)
            cov = model(xb).float()
            y1 = torch.flip(cov[0].detach(), [1])[sp_t, :]
            y2 = torch.flip(cov[1].detach(), [1])[sp_t, :]
            v1, g1 = compute_sparse_adjoint_and_val(y1, it["ti_np"], it["bi_np"], it["w_np"], targets_df)
            v2, g2 = compute_sparse_adjoint_and_val(y2, it["ti_np"], it["bi_np"], it["w_np"], targets_df)
            ti_t = torch.as_tensor(sp_np[it["ti_np"]], dtype=torch.long)
            bi_t = (L_out - 1) - torch.as_tensor(it["bi_np"], dtype=torch.long)
        else:
            xb = torch.stack([x1, x2], dim=0)
            cov = model(xb).float()
            v1, g1 = compute_sparse_adjoint_and_val(cov[0].detach(), it["ti_np"], it["bi_np"], it["w_np"], targets_df)
            v2, g2 = compute_sparse_adjoint_and_val(cov[1].detach(), it["ti_np"], it["bi_np"], it["w_np"], targets_df)
            ti_t = torch.as_tensor(it["ti_np"], dtype=torch.long)
            bi_t = torch.as_tensor(it["bi_np"], dtype=torch.long)
        s_hat = v2 - v1
        if abs(s_hat) < margin:
            n_act_ref += 1
            loss = (
                (cov[1].index_select(0, ti_t).index_select(1, bi_t) * g2).sum()
                - (cov[0].index_select(0, ti_t).index_select(1, bi_t) * g1).sum()
            )
            gs = torch.autograd.grad(loss, trunk_params, allow_unused=True)
            gp = torch.cat([(torch.zeros_like(p) if g is None else g).double().reshape(-1) for g, p in zip(gs, trunk_params)])
            sgn_real = 1.0 if it["afc_mean"] > 0 else -1.0
            sgn_self = 1.0 if s_hat >= 0 else -1.0
            ref_eqtl.add_(gp, alpha=-sgn_real / len(pair_items))
            ref_self.add_(gp, alpha=-sgn_self / len(pair_items))

    assert n_tot_b == len(pair_items)
    assert n_act_b == n_act_ref and n_act_ref > 0
    err_e = float((v_eqtl_b.double() - ref_eqtl).norm() / ref_eqtl.norm().clamp_min(1e-12))
    err_s = float((v_self_b.double() - ref_self).norm() / ref_self.norm().clamp_min(1e-12))
    assert err_e < 1e-5, f"Batched v_eqtl mismatch: rel_err={err_e}"
    assert err_s < 1e-5, f"Batched v_self mismatch: rel_err={err_s}"


# -- 4. Full synthetic multi-fold dataset helper + E2E tests ----------------------


def _make_toy_e022_fixture(tmp_path: Path):
    """Create a tiny 4-fold (fold0..fold3) hg38 + mm10 dataset with 24 tracks (6 assays,
    17 groups not needed: 20+ tracks in one RNA group for QmapCrossTrackLoss), static
    128bp cache, bin8 BED, qmap windows, eQTL pairs, and genes BED."""
    rng = np.random.default_rng(2026)
    seq_len = 512
    pool_w = 8
    tgt_len = seq_len // pool_w  # 64 bins -> 16 x 4-bin "128bp" blocks!
    n_blocks = tgt_len // 4  # 16 blocks
    n_feat = 18

    # Build 26 tracks for hg38: 20 RNA tracks in group 'gtex' (satisfies Qmap group_min=20),
    # plus 2 chip ('H3K27ac'), 1 dnase ('dnase'), 1 atac ('catlas'), 1 cage ('fantom'), 1 rna3 ('tabula')
    rows_t = []
    # 20 gtex RNA tracks (no strand pairs -> strand_pair = self)
    for i in range(20):
        rows_t.append({
            "identifier": f"GTEX_{i}", "description": f"RNA:tissue_{i % 4}",
            "assay": "rna", "group": "gtex", "strand_pair": i,
            "sum_stat": "sum_sqrt", "clip_soft": 32.0, "scale": 1.0,
        })
    extras = [
        ("CHIP_0", "CHIP:H3K27ac:a", "chip", "H3K27ac"),
        ("CHIP_1", "CHIP:H3K4me1:a", "chip", "H3K4me1"),
        ("DNASE_0", "DNASE:a", "dnase", "dnase"),
        ("ATAC_0", "ATAC:a", "atac", "catlas"),
        ("CAGE_0", "CAGE:a", "cage", "fantom"),
        ("RNA3_0", "RNA3:a", "rna3", "tabula"),
    ]
    for k, (ident, desc, assay, grp) in enumerate(extras):
        idx = 20 + k
        rows_t.append({
            "identifier": ident, "description": desc,
            "assay": assay, "group": grp, "strand_pair": idx,
            "sum_stat": "sum_sqrt", "clip_soft": 32.0, "scale": 1.0,
        })
    tdf_hg = pd.DataFrame(rows_t)
    n_t_hg = len(tdf_hg)

    # mm10: 20 tracks in one group (satisfies QmapCrossTrackLoss group_min=20)
    tdf_mm = pd.DataFrame([
        {"identifier": f"MM_{i}", "description": f"RNA:m{i}", "assay": "rna", "group": "mm_rna",
         "strand_pair": i, "sum_stat": "sum_sqrt", "clip_soft": 32.0, "scale": 1.0}
        for i in range(20)
    ])

    def _write_species(sp_dir: Path, tdf: pd.DataFrame):
        (sp_dir / "examples").mkdir(parents=True, exist_ok=True)
        tdf.to_csv(sp_dir / "targets.txt", sep="\t")
        (sp_dir / "statistics.json").write_text(json.dumps({
            "seq_length": seq_len, "target_length": tgt_len,
            "num_targets": len(tdf), "pool_width": pool_w, "seq_depth": 4, "crop_bp": 0,
        }))
        bed_rows = []
        n_per_fold = 6
        # Compute simple realistic target_hist (float16 value histogram)
        hist = np.zeros((len(tdf), dataset.NUM_HIST_BINS), dtype=np.int64)
        for fi in range(4):
            seqs = rng.integers(0, 4, size=(n_per_fold, seq_len), dtype=np.uint8)
            tgts = rng.uniform(0.1, 4.0, size=(n_per_fold, len(tdf), tgt_len)).astype(np.float16)
            for ti in range(len(tdf)):
                u = tgts[:, ti, :].view(np.uint16).ravel()
                hist[ti] += np.bincount(u, minlength=dataset.NUM_HIST_BINS)
            z = zarr.open(str(sp_dir / "examples" / f"fold{fi}.zarr"), mode="w")
            z.create_array("sequence", data=seqs)
            z.create_array("target", data=tgts)
            for wi in range(n_per_fold):
                s0 = (fi * 20 + wi) * seq_len
                bed_rows.append(("chr1", s0, s0 + seq_len, f"fold{fi}"))
        # Write target_hist to fold0..fold3 zarrs
        for fi in range(4):
            z = zarr.open(str(sp_dir / "examples" / f"fold{fi}.zarr"), mode="a")
            z.create_array("target_hist", data=hist)
        pd.DataFrame(bed_rows).to_csv(sp_dir / "sequences.bed", sep="\t", header=False, index=False)
        return pd.DataFrame(bed_rows, columns=["chrom", "start", "end", "label"])

    hg_dir = tmp_path / "hg38"
    mm_dir = tmp_path / "mm10"
    bed_hg = _write_species(hg_dir, tdf_hg)
    _write_species(mm_dir, tdf_mm)

    # Build static 128bp cache strictly for folds 2..3 (train for fold=0, cross=0 -> test=0, valid=1, train=[2,3])
    tr_mask = bed_hg["label"].isin(["fold2", "fold3"]).to_numpy()
    tr_seq_idx = np.flatnonzero(tr_mask).astype(np.int64)
    n_tr = len(tr_seq_idx)
    s2c = np.full(len(bed_hg), -1, dtype=np.int32)
    s2c[tr_seq_idx] = np.arange(n_tr, dtype=np.int32)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    feats = rng.normal(0.0, 1.0, size=(n_tr, n_blocks, n_feat)).astype(np.float16)
    lm = np.zeros((n_tr, n_blocks), dtype=bool)
    lm[:, 0] = True  # first block is lowmap
    b8 = rng.integers(1, len(BIN8_CLASSES), size=(n_tr, n_blocks), dtype=np.uint8)
    b8[:, 0] = 0
    np.save(cache_dir / "features_z_fp16.npy", feats)
    np.save(cache_dir / "lowmap_mask.npy", lm)
    np.save(cache_dir / "bin8_ccre4_ids.npy", b8)
    sub_bed = bed_hg.iloc[tr_seq_idx].reset_index(drop=True)
    np.savez(
        cache_dir / "metadata.npz",
        seq_indexes=tr_seq_idx,
        seq_index_to_cache_row=s2c,
        chrom=sub_bed["chrom"].to_numpy(str),
        start=sub_bed["start"].to_numpy(np.int64),
        end=sub_bed["end"].to_numpy(np.int64),
        split=sub_bed["label"].to_numpy(str),
    )

    # bin8 BED marking gene_var in the middle of every fold1 window
    bin8_bed = tmp_path / "bin8.bed"
    with open(bin8_bed, "w") as fh:
        for r in bed_hg.itertuples():
            fh.write(f"{r.chrom}\t{r.start + 64}\t{r.start + 320}\tgene_var\n")

    # qmap_windows_tsv (partition V = fold1)
    f1 = bed_hg[bed_hg["label"] == "fold1"].reset_index(drop=True)
    qdf = pd.DataFrame({
        "chrom": f1["chrom"], "start": f1["start"], "end": f1["end"],
        "split": "fold1", "valid_ds_idx": np.arange(len(f1)), "partition": "V",
    })
    qmap_tsv = tmp_path / "qmap_wins.tsv"
    qdf.to_csv(qmap_tsv, sep="\t", index=False)

    # genes BED + eQTL pairs strictly in folds 2..3
    genes_bed = tmp_path / "genes.bed"
    g_rows, eq_rows = [], []
    ds_tr_eval = dataset.SeqDataset(str(hg_dir), split_label="train", mode="eval", fold=0, cross=0, skip_genes=True)
    for k in range(n_tr):
        r = sub_bed.iloc[k]
        x_st = ds_tr_eval[k].sequence
        pos_in = 120
        stored_b = int(x_st[:, pos_in].argmax())
        bases = ["A", "C", "G", "T"]
        ref_b = bases[stored_b]
        alt_b = bases[(stored_b + 1) % 4]
        gid = f"ENSG{k:06d}"
        g_rows.append((r["chrom"], int(r["start"]) + 64, int(r["start"]) + 256, f"{gid}.1", 0, "+"))
        sp_w = k if r["label"] == "fold2" else k - 6
        eq_rows.append({
            "snp": f"chr1_{int(r['start']) + pos_in + 1}_{ref_b}_{alt_b}_b38",
            "gene": gid, "chrom": r["chrom"], "pos": int(r["start"]) + pos_in + 1,
            "ref": ref_b, "alt": alt_b, "afc_mean": 0.4 if k % 2 == 0 else -0.4,
            "tissues": f"tissue_{k % 4}", "split": r["label"], "window": sp_w,
            "partition": "A" if r["label"] == "fold2" else "B",
            "in_pool3_alldist_all": True,
            "pair_job_key": f"pair_{k}",
        })
    pd.DataFrame(g_rows).to_csv(genes_bed, sep="\t", header=False, index=False)
    eqtl_tsv = tmp_path / "eqtl_pairs.tsv"
    pd.DataFrame(eq_rows).to_csv(eqtl_tsv, sep="\t", index=False)

    return {
        "hg_dir": str(hg_dir), "mm_dir": str(mm_dir),
        "cache_dir": str(cache_dir), "bin8_bed": str(bin8_bed),
        "qmap_tsv": str(qmap_tsv), "eqtl_tsv": str(eqtl_tsv),
        "genes_bed": str(genes_bed), "n_t_hg": n_t_hg,
    }


def test_leakage_and_rc_alignment(tmp_path):
    fx = _make_toy_e022_fixture(tmp_path)
    tr_ds = dataset.SeqDataset(fx["hg_dir"], split_label="train", mode="train", fold=0, cross=0)
    st_ds = dataset.SeqDataset(fx["hg_dir"], split_label="valid", mode="eval", fold=0, cross=0)
    loss_p = {"loss": "poisson_tree", "split_step": 0.09, "split_knee": 4, "weight_range": 1, "weight_exp": 1}
    base_cfg = {
        "cache_dir": fx["cache_dir"], "qmap_windows_tsv": fx["qmap_tsv"],
        "bin8_bed": fx["bin8_bed"], "eqtl_pairs_tsv": fx["eqtl_tsv"],
        "genes_bed": fx["genes_bed"], "dataset": 0, "start_epoch": 1,
        "rna_groups": ["gtex"], "enforce_ieee_triton": False,
    }

    # 1. Leakage check: fold0 in qmap_windows_tsv must raise!
    bad_q = pd.read_csv(fx["qmap_tsv"], sep="\t")
    bad_q.loc[0, "split"] = "fold0"
    bad_q_p = tmp_path / "bad_q.tsv"
    bad_q.to_csv(bad_q_p, sep="\t", index=False)
    with pytest.raises(ValueError, match="LEAKAGE"):
        DualMWNSteering({**base_cfg, "qmap_windows_tsv": str(bad_q_p)}, tr_ds, st_ds, loss_p, torch.device("cpu"))

    # 2. Leakage check: fold0 in eqtl_pairs_tsv must raise!
    bad_e = pd.read_csv(fx["eqtl_tsv"], sep="\t")
    bad_e.loc[0, "split"] = "fold0"
    bad_e_p = tmp_path / "bad_e.tsv"
    bad_e.to_csv(bad_e_p, sep="\t", index=False)
    with pytest.raises(ValueError, match="LEAKAGE"):
        DualMWNSteering({**base_cfg, "eqtl_pairs_tsv": str(bad_e_p)}, tr_ds, st_ds, loss_p, torch.device("cpu"))

    # 3. Leakage check: fold0 seq_index passed to batch_weights must raise!
    dm = DualMWNSteering(base_cfg, tr_ds, st_ds, loss_p, torch.device("cpu"))
    # Calling batch_weights before first refresh must fail loudly
    bad_bd = BatchData(sequence=torch.zeros(1, 4, 512), seq_index=torch.tensor([0]), rc=torch.tensor([False]))
    with pytest.raises(RuntimeError, match="before first refresh"):
        dm.batch_weights(bad_bd, torch.device("cpu"))
    dm.last_refresh_epoch = 1
    # Give MWN non-zero weights so forward vs RC are distinct
    with torch.no_grad():
        for p in dm.mwn.parameters():
            p.normal_(0.0, 0.3)
    with pytest.raises(RuntimeError, match="LEAKAGE"):
        dm.batch_weights(bad_bd, torch.device("cpu"))

    # 4. Exact RC & shift alignment test on real SeqDataset items!
    item_fwd = tr_ds[(0, 1, False)]   # shift=+1, rc=False
    item_rc = tr_ds[(0, -1, True)]    # shift=-1, rc=True
    assert bool(item_fwd.rc.item()) is False
    assert bool(item_rc.rc.item()) is True
    bd_both = BatchData.collate([item_fwd, item_rc])
    w_both = dm.batch_weights(bd_both, torch.device("cpu"))  # (2, T, 64)
    # RC weight MUST equal exact flip of forward weight along bin axis L!
    assert torch.allclose(w_both[1], torch.flip(w_both[0], [-1]), atol=1e-6)
    # Lowmap was block 0 (32bp bins 0..3) in forward -> MUST be bins 60..63 in RC!
    assert torch.allclose(w_both[0, :, :4], torch.full((fx["n_t_hg"], 4), 0.10))
    assert torch.allclose(w_both[1, :, -4:], torch.full((fx["n_t_hg"], 4), 0.10))
    # mm10 (di=1) and warmup (ep=0) MUST be inactive!
    assert not dm.active_for(0, epoch=0)
    assert dm.active_for(0, epoch=1)
    assert not dm.active_for(1, epoch=1)


def test_end_to_end_hound_train_pl_schedulefree_and_resume(tmp_path):
    """Run 2 epochs (ep0 uniform warmup, ep1 dual refresh) via hound_train_pl with
    Schedule-Free AdamW, verify opt.eval()/opt.train() restoration, logs, model_ep1.pth,
    and clean resume to ep2."""
    from baskerville.scripts import hound_train_pl

    fx = _make_toy_e022_fixture(tmp_path)
    out_dir = tmp_path / "run_out"
    params = {
        "train": {
            "batch_size": 2,
            "optimizer": "adamw",
            "schedule": "free",
            "learning_rate": 0.005,
            "warmup_steps": 10,
            "train_epochs_max": 2,
            "loss": "poisson_tree",
            "split_step": 0.09,
            "split_knee": 4,
            "weight_range": 1,
            "weight_exp": 1,
            "qmap_form": "proj",
            "qmap_weight": [0.057, 0.02772],
            "mix_dtype": "bfloat16",
            "seed": 1,
            "num_workers": 0,
            "num_eval_workers": 0,
            "compile": False,
            "progress_bar": False,
            "eval_prep_batches": 2,
            "save_epochs": [1],
            "stop_stat": {"r": 1},
            "dual_mwn_steering": {
                "cache_dir": fx["cache_dir"],
                "qmap_windows_tsv": fx["qmap_tsv"],
                "bin8_bed": fx["bin8_bed"],
                "eqtl_pairs_tsv": fx["eqtl_tsv"],
                "genes_bed": fx["genes_bed"],
                "dataset": 0,
                "start_epoch": 1,
                "lambda_reg": 0.20,
                "n_u_windows": 4,
                "n_qmap_windows": 4,
                "n_eqtl_pairs": 8,
                "n_fd_windows": 4,
                "eqtl_margin": 1.0,  # wide margin on tiny toy model so pairs are active
                "fd_eps_rel": 1e-4,
                "max_fd_rel_err": 0.10,
                "mwn_steps": 25,
                "mwn_lr": 5e-3,
                "qmap_batch_size": 2,
                "fd_batch_size": 2,
                "eqtl_fwd_pairs": 4,
                "eqtl_bwd_pairs": 2,
                "rna_groups": ["gtex"],
                "probe_windows": 6,
                "enforce_ieee_triton": False,
            },
        },
        "model": {
            "seq_length": 512,
            "act_func": "silu",
            "trunk": [
                {"name": "ConvDNA", "out_channels": 8, "kernel_size": 5, "pool_size": 2},
                {"name": "ConvTower", "in_channels": 8, "out_channels": 8, "kernel_size": 3, "divisible_by": 4, "pool_size": 2, "repeat": 2},
            ],
            "head_human": {"name": "Final", "in_channels": 8, "num_targets": fx["n_t_hg"]},
            "head_mouse": {"name": "Final", "in_channels": 8, "num_targets": 20},
        },
    }
    p_path = tmp_path / "params.json"
    p_path.write_text(json.dumps(params))

    # Monkeypatch refresh to explicitly verify Schedule-Free opt.eval() during refresh & opt.train() after
    observed_modes = []
    orig_refresh = DualMWNSteering.refresh

    def _wrapped_refresh(self, module, epoch):
        res = orig_refresh(self, module, epoch)
        opt = module._raw_optimizer()
        observed_modes.append(("inside_refresh", bool(opt.param_groups[0]["train_mode"]), bool(module.model.training)))
        return res

    from baskerville.lightning.module import SeqNNModule
    orig_step = SeqNNModule.training_step

    def _wrapped_step(self, batch, batch_idx):
        if self.current_epoch == 1 and batch_idx == 0:
            opt = self._raw_optimizer()
            observed_modes.append(("first_train_step_ep1", bool(opt.param_groups[0]["train_mode"]), bool(self.model.training)))
        return orig_step(self, batch, batch_idx)

    DualMWNSteering.refresh = _wrapped_refresh
    SeqNNModule.training_step = _wrapped_step
    try:
        mod = hound_train_pl.main([
            "-o", str(out_dir), "--fold", "0", "--cross", "0",
            "--accelerator", "cpu", "--devices", "1",
            str(p_path), fx["hg_dir"], fx["mm_dir"],
        ])
    finally:
        DualMWNSteering.refresh = orig_refresh
        SeqNNModule.training_step = orig_step

    assert ("inside_refresh", False, False) in observed_modes, f"Expected opt.eval()+model.eval() in refresh: {observed_modes}"
    assert ("first_train_step_ep1", True, True) in observed_modes, f"Expected opt.train()+model.train() restored: {observed_modes}"
    assert not mod.loss_nan
    assert (out_dir / "COMPLETE").exists()
    assert (out_dir / "model_ep1.pth").exists()
    assert (out_dir / "mwn_log.tsv").exists()
    assert (out_dir / "mwn_weights_ep1.tsv").exists()

    mlog = pd.read_csv(out_dir / "mwn_log.tsv", sep="\t")
    assert len(mlog) == 1 and int(mlog.loc[0, "epoch"]) == 1
    assert float(mlog.loc[0, "abs_cos_vqmap_u"]) <= 1e-6
    assert float(mlog.loc[0, "abs_cos_vqmap_self"]) <= 1e-6
    assert float(mlog.loc[0, "abs_cos_veqtl_u"]) <= 1e-6
    assert float(mlog.loc[0, "abs_cos_veqtl_self"]) <= 1e-6
    assert abs(float(mlog.loc[0, "lowmap_w"]) - 0.10) < 1e-4
    for a in ASSAY_NAMES:
        assert abs(float(mlog.loc[0, f"mean_w_{a}"]) - 1.0) < 1e-4

    # Resume for epoch 2 (verifies last.ckpt dual_mwn restore + EMA + r_w_prev logging!)
    params["train"]["train_epochs_max"] = 3
    params["train"]["save_epochs"] = [1, 2]
    p_path.write_text(json.dumps(params))
    mod2 = hound_train_pl.main([
        "-o", str(out_dir), "--fold", "0", "--cross", "0",
        "--accelerator", "cpu", "--devices", "1",
        str(p_path), fx["hg_dir"], fx["mm_dir"],
    ])
    assert not mod2.loss_nan
    assert (out_dir / "model_ep2.pth").exists()
    assert (out_dir / "mwn_weights_ep2.tsv").exists()
    mlog2 = pd.read_csv(out_dir / "mwn_log.tsv", sep="\t")
    assert list(mlog2["epoch"].astype(int)) == [1, 2]
    assert np.isfinite(float(mlog2.loc[1, "cos_vqmap_prev"]))
    assert np.isfinite(float(mlog2.loc[1, "cos_veqtl_prev"]))
    assert np.isfinite(float(mlog2.loc[1, "r_w_prev_all"]))


# -- 5. Round 11 Proposal 1: Pure eQTL all-17g mode + cadence + freeze + resume ---


def test_single_annot_mwn_1929_params_and_fit():
    torch.manual_seed(11)
    N, F, G = 2048, 18, 17
    g2a = np.array([5, 5, 5, 5, 5, 5, 5, 5, 1, 2, 4, 3, 0, 2, 0, 0, 1], dtype=np.int64)
    gcounts = np.array([16, 32, 16, 24, 24, 24, 8, 16, 48, 36, 48, 90, 79, 88, 55, 64, 100], dtype=np.int64)
    mwn = SingleAnnotMWN(n_feat=F, n_groups=G, emb_dim=8, hidden=64)
    n_params = sum(p.numel() for p in mwn.parameters())
    assert n_params == 1929, f"Expected exact 1,929 params for Annot-MWN 17g, got {n_params}"

    x = torch.randn(N, F)
    nm = torch.ones(N, dtype=torch.bool)
    nm[:100] = False
    s_eqtl = torch.randn(N, G)
    g2a_t = torch.as_tensor(g2a, dtype=torch.long)
    gc_t = torch.as_tensor(gcounts, dtype=torch.float32)

    stats = fit_single_mwn(mwn, x, nm, s_eqtl, g2a_t, gc_t, lambda_reg=0.20, steps=40, lr=5e-3, lowmap_val=0.10)
    assert stats["rms_s_eqtl_all17"] > 0.0
    with torch.no_grad():
        z = mwn(x)
        w, _ = stabilize_weights(z, nm, g2a_t, gc_t, lowmap_val=0.10)
    assert w.shape == (N, G)
    assert torch.allclose(w[~nm], torch.full_like(w[~nm], 0.10))
    for a in range(len(ASSAY_NAMES)):
        gm = g2a_t == a
        wa = nm.float().unsqueeze(1) * gc_t[gm].unsqueeze(0)
        mean_a = float((w[:, gm] * wa).sum() / wa.sum())
        assert abs(mean_a - 1.0) < 1e-5
    # Verify non-trivial weights learned across BOTH ChIP and non-ChIP groups
    assert float(w[nm][:, g2a == 5].std()) > 1e-3
    assert float(w[nm][:, g2a != 5].std()) > 1e-3


def test_eqtl_all17_zero_fold1_leakage_and_cadence(tmp_path):
    fx = _make_toy_e022_fixture(tmp_path)
    tr_ds = dataset.SeqDataset(fx["hg_dir"], split_label="train", mode="train", fold=0, cross=0)
    st_ds = dataset.SeqDataset(fx["hg_dir"], split_label="valid", mode="eval", fold=0, cross=0)
    loss_p = {"loss": "poisson_tree", "split_step": 0.09, "split_knee": 4, "weight_range": 1, "weight_exp": 1}

    base_cfg = {
        "mode": "eqtl_all17",
        "cache_dir": fx["cache_dir"],
        "eqtl_pairs_tsv": fx["eqtl_tsv"],
        "genes_bed": fx["genes_bed"],
        "dataset": 0,
        "start_epoch": 4,
        "refresh_every": 2,
        "end_epoch": 32,
        "n_fd_windows": 128,
        "enforce_ieee_triton": False,
    }

    # Refuses qmap_windows_tsv in eqtl_all17 mode
    with pytest.raises(ValueError, match="LEAKAGE"):
        DualMWNConfig.from_dict({**base_cfg, "qmap_windows_tsv": fx["qmap_tsv"]})

    # Refuses non-None steer_ds (fold1) in eqtl_all17 mode
    with pytest.raises(ValueError, match="LEAKAGE"):
        DualMWNSteering(base_cfg, tr_ds, st_ds, loss_p, torch.device("cpu"))

    # Refuses fold1 eQTL pairs in eqtl_pairs_tsv
    bad_e = pd.read_csv(fx["eqtl_tsv"], sep="\t")
    bad_e.loc[0, "split"] = "fold1"
    bad_e_p = tmp_path / "bad_e_f1.tsv"
    bad_e.to_csv(bad_e_p, sep="\t", index=False)
    with pytest.raises(ValueError, match="LEAKAGE"):
        DualMWNSteering({**base_cfg, "eqtl_pairs_tsv": str(bad_e_p)}, tr_ds, None, loss_p, torch.device("cpu"))

    # Exact cadence & freeze schedule check over ep 0..79
    dm = DualMWNSteering(base_cfg, tr_ds, None, loss_p, torch.device("cpu"))
    assert dm.steer_ds is None and dm.qmap_df is None and dm.qmap_loss is None
    assert isinstance(dm.mwn, SingleAnnotMWN)

    due_eps = []
    for ep in range(80):
        assert dm.active_for(0, ep) == (ep >= 4)
        assert not dm.active_for(1, ep)  # mm10 strictly unweighted
        if dm.due(ep):
            due_eps.append(ep)
            dm.last_refresh_epoch = ep
    expected_eps = list(range(4, 33, 2))  # 4, 6, ..., 32 (15 refreshes)
    assert due_eps == expected_eps and len(due_eps) == 15


def test_eqtl_all17_e2e_freeze_and_leg1_leg2_resume(tmp_path):
    """End-to-end test of Round 11 Proposal 1 (`eqtl_all17`):
      - Leg 1 runs ep 0..4 with `start_epoch=1, refresh_every=2, end_epoch=3`:
          ep0: uniform warmup
          ep1: refresh #1
          ep2: skip refresh (uses ep1 MWN)
          ep3: refresh #2 (final refresh)
          ep4: frozen phase (0 refreshes, uses ep3 MWN)
      - Leg 2 resumes from `last.ckpt` for ep 5..6 (frozen phase):
          * restores frozen ep3 MWN params & corpus_mean_z/w BIT-FOR-BIT
          * performs ZERO refreshes on ep 5..6
          * produces BIT-FOR-BIT identical batch_weights as Leg 1
          * preserves Schedule-Free AdamW opt.train()/opt.eval() state
      - Also tests mid-refresh-phase resume (stop after ep1, resume ep2..3).
    """
    from baskerville.scripts import hound_train_pl
    from baskerville.lightning.module import SeqNNModule

    fx = _make_toy_e022_fixture(tmp_path)
    out_dir = tmp_path / "r11_run"
    params = {
        "train": {
            "batch_size": 2,
            "optimizer": "adamw",
            "schedule": "free",
            "learning_rate": 0.005,
            "warmup_steps": 10,
            "train_epochs_max": 2,  # Phase A: ep 0..1 (mid-refresh resume test)
            "patience": 80,
            "loss": "poisson_tree",
            "split_step": 0.09,
            "split_knee": 4,
            "weight_range": 1,
            "weight_exp": 1,
            "qmap_form": "proj",
            "qmap_weight": [0.057, 0.02772],
            "mix_dtype": "bfloat16",
            "seed": 1,
            "num_workers": 0,
            "num_eval_workers": 0,
            "compile": False,
            "progress_bar": False,
            "eval_prep_batches": 2,
            "save_epochs": [1, 3, 6],
            "stop_stat": {"r": 1},
            "dual_mwn_steering": {
                "mode": "eqtl_all17",
                "cache_dir": fx["cache_dir"],
                "eqtl_pairs_tsv": fx["eqtl_tsv"],
                "genes_bed": fx["genes_bed"],
                "dataset": 0,
                "start_epoch": 1,
                "refresh_every": 2,
                "end_epoch": 3,
                "lambda_reg": 0.20,
                "n_u_windows": 4,
                "n_eqtl_pairs": 8,
                "n_fd_windows": 8,
                "eqtl_margin": 1.0,
                "fd_eps_rel": 1e-4,
                "max_fd_rel_err": 0.10,
                "mwn_steps": 25,
                "mwn_lr": 5e-3,
                "fd_batch_size": 2,
                "eqtl_fwd_pairs": 4,
                "eqtl_bwd_pairs": 2,
                "probe_windows": 6,
                "enforce_ieee_triton": False,
            },
        },
        "model": {
            "seq_length": 512,
            "act_func": "silu",
            "trunk": [
                {"name": "ConvDNA", "out_channels": 8, "kernel_size": 5, "pool_size": 2},
                {"name": "ConvTower", "in_channels": 8, "out_channels": 8, "kernel_size": 3, "divisible_by": 4, "pool_size": 2, "repeat": 2},
            ],
            "head_human": {"name": "Final", "in_channels": 8, "num_targets": fx["n_t_hg"]},
            "head_mouse": {"name": "Final", "in_channels": 8, "num_targets": 20},
        },
    }
    p_path = tmp_path / "params_r11.json"

    # Phase A: ep 0..1 (ep0 uniform, ep1 refresh #1)
    p_path.write_text(json.dumps(params))
    mod_a = hound_train_pl.main([
        "-o", str(out_dir), "--fold", "0", "--cross", "0",
        "--accelerator", "cpu", "--devices", "1",
        str(p_path), fx["hg_dir"], fx["mm_dir"],
    ])
    assert mod_a.steer_data is None and mod_a.dual_mwn.steer_ds is None
    assert mod_a.dual_mwn.last_refresh_epoch == 1
    assert (out_dir / "model_ep1.pth").exists()
    assert (out_dir / "mwn_state_ep1.pt").exists()

    # Phase B (Leg 1 continuation): resume ep 2..4 (ep2 skip, ep3 refresh #2, ep4 frozen!)
    params["train"]["train_epochs_max"] = 5
    p_path.write_text(json.dumps(params))
    refreshes_b = []
    orig_refresh = DualMWNSteering.refresh

    def _spy_refresh_b(self, module, epoch):
        refreshes_b.append(epoch)
        return orig_refresh(self, module, epoch)

    DualMWNSteering.refresh = _spy_refresh_b
    try:
        mod_b = hound_train_pl.main([
            "-o", str(out_dir), "--fold", "0", "--cross", "0",
            "--accelerator", "cpu", "--devices", "1",
            str(p_path), fx["hg_dir"], fx["mm_dir"],
        ])
    finally:
        DualMWNSteering.refresh = orig_refresh

    assert refreshes_b == [3], f"Expected single refresh at ep 3, got {refreshes_b}"
    assert mod_b.dual_mwn.last_refresh_epoch == 3
    assert (out_dir / "model_ep3.pth").exists()
    assert (out_dir / "mwn_state_ep3.pt").exists()
    assert not (out_dir / "mwn_state_ep2.pt").exists()
    assert not (out_dir / "mwn_state_ep4.pt").exists()

    # Capture frozen ep-3 MWN state & sample batch_weights from Leg 1
    ep3_state_leg1 = {k: v.detach().cpu().clone() for k, v in mod_b.dual_mwn.mwn.state_dict().items()}
    ep3_mz_leg1 = mod_b.dual_mwn.corpus_mean_z.detach().cpu().clone()
    ep3_mw_leg1 = mod_b.dual_mwn.corpus_mean_w.detach().cpu().clone()
    probe_tr = dataset.SeqDataset(fx["hg_dir"], split_label="train", mode="train", fold=0, cross=0)
    probe_bd = BatchData.collate([probe_tr[(0, 0, False)], probe_tr[(1, 0, True)]])
    w_leg1 = mod_b.dual_mwn.batch_weights(probe_bd, torch.device("cpu")).clone()

    # Phase C (Leg 2 resume in frozen phase): resume ep 5..6 -> ZERO refreshes, bit-for-bit frozen MWN!
    params["train"]["train_epochs_max"] = 7
    p_path.write_text(json.dumps(params))
    refreshes_c = []
    step_modes_c = []

    def _spy_refresh_c(self, module, epoch):
        refreshes_c.append(epoch)
        return orig_refresh(self, module, epoch)

    orig_step = SeqNNModule.training_step

    def _spy_step_c(self, batch, batch_idx):
        if batch_idx == 0:
            opt = self._raw_optimizer()
            step_modes_c.append((self.current_epoch, bool(opt.param_groups[0]["train_mode"]), bool(self.model.training)))
        return orig_step(self, batch, batch_idx)

    DualMWNSteering.refresh = _spy_refresh_c
    SeqNNModule.training_step = _spy_step_c
    try:
        mod_c = hound_train_pl.main([
            "-o", str(out_dir), "--fold", "0", "--cross", "0",
            "--accelerator", "cpu", "--devices", "1",
            str(p_path), fx["hg_dir"], fx["mm_dir"],
        ])
    finally:
        DualMWNSteering.refresh = orig_refresh
        SeqNNModule.training_step = orig_step

    assert refreshes_c == [], f"Expected ZERO refreshes in frozen Leg 2, got {refreshes_c}"
    assert step_modes_c == [(5, True, True), (6, True, True)], f"Schedule-Free state drift on Leg 2: {step_modes_c}"
    assert mod_c.dual_mwn.last_refresh_epoch == 3
    assert (out_dir / "model_ep6.pth").exists()
    assert not mod_c.loss_nan

    # Bit-for-bit parity of frozen MWN parameters, corpus stats, and batch_weights across Leg 1 -> Leg 2
    for k, v1 in ep3_state_leg1.items():
        assert torch.equal(v1, mod_c.dual_mwn.mwn.state_dict()[k].detach().cpu()), f"MWN param {k} drifted!"
    assert torch.equal(ep3_mz_leg1, mod_c.dual_mwn.corpus_mean_z.detach().cpu())
    assert torch.equal(ep3_mw_leg1, mod_c.dual_mwn.corpus_mean_w.detach().cpu())
    w_leg2 = mod_c.dual_mwn.batch_weights(probe_bd, torch.device("cpu"))
    assert torch.equal(w_leg1, w_leg2), "batch_weights drifted across Leg 1 -> Leg 2 resume!"

    # Verify mwn_log.tsv integrity across all 3 resumes
    mlog = pd.read_csv(out_dir / "mwn_log.tsv", sep="\t")
    assert list(mlog["epoch"].astype(int)) == [1, 3]
    assert (mlog["abs_cos_veqtl_u"] <= 1e-6).all()
    assert (mlog["abs_cos_veqtl_self"] <= 1e-6).all()
    assert (mlog["seconds_qmap"] == 0.0).all()
    assert mlog["fd_sumcheck_qmap"].isna().all()
    assert (mlog["fd_sumcheck_eqtl"] <= 0.10).all()
    for a in ASSAY_NAMES:
        assert ((mlog[f"mean_w_{a}"] - 1.0).abs() < 1e-4).all()
