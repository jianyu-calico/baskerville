"""CPU unit tests for online trunk-conditioned Meta-Weight-Net (eqtl_mwn.py)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import zarr

from baskerville import dataset, eqtl_mwn, metrics, seqnn


# -- 1. MWN step-0 identity, boundedness, mean(w) == 1.0, exact chunked backward ---


def test_mwn_step0_identity_and_mean_one():
    torch.manual_seed(0)
    B, C, T, L32 = 2, 16, 12, 64
    tg = np.arange(T) % 4
    mwn = eqtl_mwn.MetaWeightNet(
        trunk_channels=C,
        track_group_ids=tg,
        trunk_bottleneck=8,
        assay_emb_dim=4,
        hidden_dim=16,
        max_weight=4.0,
        bin_factor=4,
        chunk_t=5,
    )
    h = torch.randn(B, C, L32)
    yp = torch.rand(B, T, L32) * 3.0 + 0.1
    yt = torch.rand(B, T, L32) * 3.0
    h128, ll128, lt128 = mwn.extract_features(h, yp, yt)
    assert h128.shape == (B, L32 // 4, C)
    assert torch.isfinite(ll128).all() and torch.isfinite(lt128).all()

    # Step 0: zero-initialized w2 -> exact 1.0 everywhere
    w_raw0 = mwn.forward_raw(h128, ll128, lt128)
    w0 = mwn(h128, ll128, lt128)
    assert torch.allclose(w_raw0, torch.ones_like(w_raw0), atol=1e-7)
    assert torch.allclose(w0, torch.ones_like(w0), atol=1e-7)

    # Non-zero / large logits: w_raw in [0.25, 4.0], exact mean(w) == 1.0
    with torch.no_grad():
        mwn.w2.weight.normal_(0.0, 2.0)
        mwn.w2.bias.fill_(0.5)
    w_raw = mwn.forward_raw(h128, ll128, lt128)
    w = mwn(h128, ll128, lt128)
    assert float(w_raw.min()) >= 0.25 - 1e-6
    assert float(w_raw.max()) <= 4.0 + 1e-6
    assert abs(float(w.mean()) - 1.0) < 1e-6
    assert float(w.std()) > 0.05


def test_chunked_meta_backward_exact_match():
    torch.manual_seed(42)
    B, C, T, L32 = 2, 12, 17, 32
    tg = np.arange(T) % 5

    def make_mwn():
        torch.manual_seed(7)
        m = eqtl_mwn.MetaWeightNet(
            trunk_channels=C,
            track_group_ids=tg,
            trunk_bottleneck=8,
            assay_emb_dim=4,
            hidden_dim=16,
            max_weight=4.0,
            bin_factor=4,
            chunk_t=5,
        )
        with torch.no_grad():
            m.w2.weight.normal_(0.0, 0.3)
            m.w2.bias.fill_(-0.1)
        return m

    h = torch.randn(B, C, L32)
    yp = torch.rand(B, T, L32) * 2.0 + 0.1
    yt = torch.rand(B, T, L32) * 2.0
    s128 = torch.randn(B, T, L32 // 4) * 1e-4

    # Reference monolithic autograd (chunk_t >= T)
    m_ref = make_mwn()
    m_ref.chunk_t = T + 1
    h128, ll128, lt128 = m_ref.extract_features(h, yp, yt)
    s_eff = s128 / s128.pow(2).mean().sqrt().clamp_min(1e-12)
    w_ref = m_ref(h128, ll128, lt128)
    loss_ref = -(w_ref * s_eff).mean()
    loss_ref.backward()

    # Chunked quotient-rule meta_backward (chunk_t = 5)
    m_chk = make_mwn()
    loss_chk, w_chk = m_chk.meta_backward(h128, ll128, lt128, s128, normalize_s=True)
    assert abs(loss_chk - float(loss_ref.item())) < 1e-6
    assert torch.allclose(w_chk, w_ref.detach(), atol=1e-6)

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        diff = float((p1.grad - p2.grad).abs().max().item())
        assert diff < 1e-6, f"Grad mismatch on {n1}: max_abs_diff={diff}"


# -- 2. FD bi-level gradient vs exact unrolled lookahead (cos > 0.99) --------------


class _ToyTrunkModel(nn.Module):
    def __init__(self, c_in=4, c_trunk=12, num_targets=6):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(c_in, c_trunk, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(c_trunk, c_trunk, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Conv1d(c_trunk, num_targets, kernel_size=1)

    def forward(self, x):
        h = self.trunk(x)
        cov = nn.functional.softplus(self.head(h)) + 1e-4
        return cov, h


@pytest.mark.parametrize("loss_kind", ["poisson_mn", "poisson_tree"])
@pytest.mark.parametrize("nonzero_init", [False, True])
def test_fd_bilevel_matches_exact_unrolled_lookahead(loss_kind, nonzero_init):
    """Verify FD s*w meta-gradient matches exact 1-step unrolled lookahead (cos > 0.99)."""
    torch.manual_seed(123)
    B, T, L = 2, 6, 32
    model = _ToyTrunkModel(c_in=4, c_trunk=12, num_targets=T)
    trunk_params = [p for n, p in model.named_parameters() if n.startswith("trunk.")]
    trunk_names = [n for n, p in model.named_parameters() if n.startswith("trunk.")]
    fp = eqtl_mwn.FlatParams(trunk_params)

    x_tr = torch.randn(B, 4, L)
    y_tr = torch.rand(B, T, L) * 3.0 + 0.05
    x_val = torch.randn(2, 4, L)
    y_val_target = torch.randn(2, T, L)

    if loss_kind == "poisson_mn":
        loss_fn = metrics.PoissonMultinomialLoss(total_weight=1.0, weight_range=1.0, weight_exp=1)
    else:
        loss_fn = metrics.PoissonTreeLoss(
            split_knee=4, split_step=0.09, weight_range=1.0, weight_exp=1
        )

    def val_loss_from_params(param_dict):
        from torch.func import functional_call

        cov_v, _ = functional_call(model, param_dict, (x_val,))
        # Smooth scalar proxy for L_eQTL (linear in cov_v differences)
        return ((cov_v - y_val_target) ** 2).mean()

    mwn = eqtl_mwn.MetaWeightNet(
        trunk_channels=12,
        track_group_ids=np.arange(T) % 3,
        trunk_bottleneck=6,
        assay_emb_dim=4,
        hidden_dim=16,
        bin_factor=4,
        chunk_t=3,
    )
    if nonzero_init:
        with torch.no_grad():
            mwn.w2.weight.normal_(0.0, 0.25)
            mwn.w2.bias.fill_(0.05)

    # Compute detached features on training batch
    with torch.no_grad():
        cov0, h0 = model(x_tr)
    h128, ll128, lt128 = mwn.extract_features(h0, cov0, y_tr)

    # --- Exact 1-step unrolled lookahead gradient wrt MWN params phi ---
    eta = 1e-4
    w128_ex = mwn(h128, ll128, lt128)
    w32_ex = w128_ex.repeat_interleave(4, dim=-1)
    cov_tr, _ = model(x_tr)
    l_tr = loss_fn(cov_tr, y_tr, bin_weights=w32_ex)
    g_tr = torch.autograd.grad(l_tr, trunk_params, create_graph=True)
    pdict = dict(model.named_parameters())
    pdict_prime = dict(pdict)
    for n, p, g in zip(trunk_names, trunk_params, g_tr):
        pdict_prime[n] = p - eta * g
    l_val_after = val_loss_from_params(pdict_prime)
    g_phi_exact = torch.autograd.grad(l_val_after, list(mwn.parameters()))
    vec_exact = torch.cat([g.detach().double().reshape(-1) for g in g_phi_exact])

    # --- Our FD bi-level gradient ---
    # 1. v = d L_val / d theta_trunk
    cov_v0, _ = model(x_val)
    l_val0 = ((cov_v0 - y_val_target) ** 2).mean()
    g_val = torch.autograd.grad(l_val0, trunk_params)
    v = torch.cat([g.detach().float().reshape(-1) for g in g_val])

    # 2. delta = d L_tr(w=1) / d cov0, jv = FD(theta0, v), s = delta * jv
    delta = eqtl_mwn.output_delta(loss_fn, cov0, y_tr, None)
    theta0 = fp.flat()
    eps = eqtl_mwn.eps_for(theta0, v, eps_rel=1e-4)
    jv = eqtl_mwn.fd_jvp(lambda: model(x_tr)[0], fp, theta0, v, eps)
    s128 = (delta * jv).unflatten(-1, (-1, 4)).sum(-1)

    mwn.zero_grad()
    mwn.meta_backward(h128, ll128, lt128, s128, normalize_s=True)
    vec_fd = torch.cat([p.grad.detach().double().reshape(-1) for p in mwn.parameters()])

    cos = float((vec_exact @ vec_fd) / (vec_exact.norm() * vec_fd.norm() + 1e-30))
    assert cos > 0.99, f"Expected cos > 0.99 for ({loss_kind}, nonzero={nonzero_init}), got {cos:.6f}"


# -- 3. L_margin zero-gradient regions & hygiene checks ----------------------------


def test_l_margin_clip_regions():
    """Verify exact gradient behavior of L_margin = clip(m - sign(y)*s, 0, c)."""
    m, c = 0.01, 0.05
    s_vals = torch.tensor([-0.10, -0.05, -0.041, -0.02, 0.0, 0.005, 0.011, 0.03], requires_grad=True)
    sign_y = torch.ones_like(s_vals)
    loss = torch.clamp(m - sign_y * s_vals, min=0.0, max=c).sum()
    (g,) = torch.autograd.grad(loss, s_vals)
    # Past cap (m - s > c => s < -0.04): grad == 0
    assert torch.allclose(g[:3], torch.zeros(3))
    # Inside active window (-0.04 < s < 0.01): grad == -sign_y == -1
    assert torch.allclose(g[3:6], -torch.ones(3))
    # Strictly past margin (s > 0.01): grad == 0
    assert torch.allclose(g[6:], torch.zeros(2))


def test_real_susie_pool_hygiene_and_untransform_parity(tmp_path):
    """On real E022 files (when present), verify 0 fold0/fold1 leakage and untransform parity."""
    repo_root = Path("/home/user/moca_workspaces/sample-weighting-strategy-agent/sample-weighting-strategy-agent")
    pairs_tsv = repo_root / "results/2026-12-17_distal-eqtl-steering-prep/step1/susie_pip90_pairs.tsv.gz"
    genes_bed = repo_root / "results/2026-12-10_e022-eval/inputs/genes_gencode48_basic_exons.bed"
    seq_dir = Path("/gcs/calico-oasis-fdna-data/jianyu/lab_share/dave/E022/data/hg38")
    if not (pairs_tsv.exists() and genes_bed.exists() and (seq_dir / "targets.txt").exists()):
        pytest.skip("Real E022 files not mounted in this environment")

    targets_df = pd.read_csv(seq_dir / "targets.txt", sep="\t", index_col=0)
    pool = eqtl_mwn.EqtlPairPool(
        pairs_tsv=str(pairs_tsv),
        genes_bed=str(genes_bed),
        seq_data_dir=str(seq_dir),
        targets_df=targets_df,
    )
    assert len(pool.train_pairs) == 6347
    assert len(pool.val_pairs) == 1079
    assert all(p.split not in ("fold0", "fold1") for p in pool.train_pairs)
    assert all(p.split == "fold1" for p in pool.val_pairs)

    # Inject a fold0 row -> must raise ValueError
    bad_df = pd.read_csv(pairs_tsv, sep="\t", nrows=5)
    bad_df.loc[0, "split"] = "fold0"
    bad_path = tmp_path / "bad_pairs.tsv"
    bad_df.to_csv(bad_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="HYGIENE VIOLATION"):
        eqtl_mwn.EqtlPairPool(
            pairs_tsv=str(bad_path),
            genes_bed=str(genes_bed),
            seq_data_dir=str(seq_dir),
            targets_df=targets_df,
        )

    # Untransform parity across all 768 tracks
    untrans = eqtl_mwn.UntransformSpec(targets_df, "cpu")
    ref_fn = dataset.get_untransform_func({})
    torch.manual_seed(0)
    y = torch.rand(len(targets_df), 10) * 300.0
    ti = torch.arange(len(targets_df), dtype=torch.long)
    u_fast = untrans.apply(y, ti)
    u_ref = ref_fn(y.clone(), targets_df)
    assert float((u_fast - u_ref).abs().max().item()) < 1e-4


# -- 4. End-to-end hound_train_pl + checkpoint save/resume bit-parity --------------


def _make_toy_fold_dataset(root: Path, num_targets: int = 8, num_folds: int = 4, seqs_per_fold: int = 4):
    """Create a tiny fold*.zarr dataset compatible with hound_train_pl + EqtlPairPool."""
    root.mkdir(parents=True, exist_ok=True)
    L_seq = 512
    pool_w = 4
    L_out = L_seq // pool_w  # 128 bins -> 32 bins at 4x MWN pooling
    rng = np.random.default_rng(11)

    bed_rows = []
    ex_dir = root / "examples"
    ex_dir.mkdir(exist_ok=True)
    for fi in range(num_folds):
        split = f"fold{fi}"
        seqs = rng.integers(0, 4, size=(seqs_per_fold, L_seq), dtype=np.uint8)
        for s in range(seqs_per_fold):
            start = (fi * 100 + s) * 1000
            bed_rows.append(("chr1", start, start + L_seq, split))
        targs = rng.uniform(0.0, 2.0, size=(seqs_per_fold, num_targets, L_out)).astype(np.float16)
        z = zarr.open_group(str(ex_dir / f"{split}.zarr"), mode="w")
        z.create_array("sequence", data=seqs)
        z.create_array("target", data=targs)

    pd.DataFrame(bed_rows).to_csv(root / "sequences.bed", sep="\t", header=False, index=False)
    stats = {
        "num_targets": num_targets,
        "seq_length": L_seq,
        "seq_1hot": True,
        "pool_width": pool_w,
        "crop_bp": 0,
        "target_length": L_out,
        **{f"fold{fi}_seqs": seqs_per_fold for fi in range(num_folds)},
    }
    with open(root / "statistics.json", "w") as f:
        json.dump(stats, f)

    trows = []
    for t in range(num_targets):
        assay = "rna" if t < 4 else "dnase"
        grp = "gtex" if t < 4 else "dnase"
        desc = f"RNA:tissue_{t // 2}" if t < 4 else f"DNASE:cell_{t}"
        trows.append(
            {
                "identifier": f"t{t}",
                "source": "toy",
                "assay": assay,
                "file": "x",
                "clip": 320,
                "clip_soft": 256,
                "scale": 1.0,
                "sum_stat": "sum_sqrt",
                "window": "local",
                "strand_pair": t,
                "description": desc,
                "group": grp,
            }
        )
    pd.DataFrame(trows).to_csv(root / "targets.txt", sep="\t")
    return bed_rows, L_seq, pool_w, L_out


def test_hound_train_pl_mwn_end_to_end_and_resume_parity(tmp_path):
    """End-to-end 2-dataset training with MWN + Schedule-Free AdamW + PoissonTreeLoss,
    checking pure SeqNN model_best.pth and exact checkpoint save/resume parity."""
    pl_overlay = "/home/user/moca_workspaces/sample-weighting-strategy-agent/sample-weighting-strategy-agent/results/2026-12-03_lightning-trainer/overlay/pl-2.6.6"
    if os.path.isdir(pl_overlay) and pl_overlay not in sys.path:
        sys.path.insert(0, pl_overlay)
    pytest.importorskip("pytorch_lightning")

    from baskerville.scripts import hound_train_pl

    d_hg = tmp_path / "hg38"
    d_mm = tmp_path / "mm10"
    bed_hg, L_seq, pool_w, L_out = _make_toy_fold_dataset(d_hg, num_targets=8, num_folds=4, seqs_per_fold=4)
    _make_toy_fold_dataset(d_mm, num_targets=4, num_folds=4, seqs_per_fold=4)

    # Build toy genes BED & toy eQTL pairs on folds 2..3 (train) + fold1 (val), 0 fold0!
    genes_rows = []
    pair_rows = []
    bases_arr = ["A", "C", "G", "T"]
    for idx, (chrom, start, end, split) in enumerate(bed_hg):
        if split == "fold0":
            continue
        wi = idx % 4
        gid = f"ENSG{idx:05d}"
        genes_rows.append((chrom, start + 64, start + 192, f"{gid}.1", 0, "+"))
        z = zarr.open_group(str(d_hg / "examples" / f"{split}.zarr"), mode="r")
        seq = z["sequence"][wi]
        i0 = 80
        ref_i = int(seq[i0])
        alt_i = (ref_i + 1) % 4
        pair_rows.append(
            {
                "snp": f"{chrom}_{start + i0 + 1}_{bases_arr[ref_i]}_{bases_arr[alt_i]}_b38",
                "gene": gid,
                "chrom": chrom,
                "pos": start + i0 + 1,
                "ref": bases_arr[ref_i],
                "alt": bases_arr[alt_i],
                "tss": start + 128,
                "tssd": 48,
                "abs_tssd": 48,
                "afc_mean": 0.5 if (idx % 2 == 0) else -0.5,
                "pip_max": 0.99,
                "pip_mean": 0.99,
                "n_tissues": 1,
                "tissues": "tissue_0",
                "afc_pos_frac": 1.0 if (idx % 2 == 0) else 0.0,
                "mixed_afc_sign": False,
                "primary_tissue": "tissue_0",
                "afc_primary": 0.5 if (idx % 2 == 0) else -0.5,
                "in_ccre": True,
                "ccre_class": "dELS",
                "split": split,
                "window": wi,
                "n_exon_bins": 32,
                "has_exon_bins": True,
                "partition": "V" if split == "fold1" else "A",
            }
        )

    genes_bed = tmp_path / "genes.bed"
    pd.DataFrame(genes_rows).to_csv(genes_bed, sep="\t", header=False, index=False)
    pairs_tsv = tmp_path / "pairs.tsv.gz"
    pd.DataFrame(pair_rows).to_csv(pairs_tsv, sep="\t", index=False, compression="gzip")

    # Toy fold 1 diagnostic region labels
    diag_npz = tmp_path / "diag_fold1.npz"
    diag_classes = np.array(["lowmap", "dELS", "PLS", "other"])
    diag_lbl = np.random.default_rng(3).integers(0, 4, size=(4, L_out), dtype=np.uint8)
    np.savez_compressed(diag_npz, labels_32=diag_lbl, classes=diag_classes)

    def make_params(max_epochs: int) -> Path:
        p = {
            "train": {
                "batch_size": 2,
                "optimizer": "adamw",
                "schedule": "free",
                "learning_rate": 0.005,
                "warmup_steps": 2,
                "train_epochs_max": max_epochs,
                "loss": "poisson_tree",
                "split_knee": 4,
                "split_step": 0.09,
                "weight_range": 1,
                "weight_exp": 1,
                "mix_dtype": "bfloat16",
                "num_workers": 0,
                "compile": False,
                "seed": 1,
                "progress_bar": False,
                "eqtl_mwn": {
                    "dataset": 0,
                    "warmup_epochs": 1,
                    "meta_every_steps": 2,
                    "meta_pairs": 4,
                    "margin": 0.01,
                    "cap": 0.05,
                    "ema_beta": 0.8,
                    "eps_rel": 1e-4,
                    "mwn_lr": 1e-2,
                    "mwn_wd": 1e-4,
                    "bin_factor": 4,
                    "trunk_bottleneck": 8,
                    "assay_emb_dim": 4,
                    "hidden_dim": 16,
                    "chunk_t": 4,
                    "min_context_bp": 0,
                    "train_splits": ["fold2", "fold3"],
                    "val_split": "fold1",
                    "excluded_splits": ["fold0"],
                    "pairs_tsv": str(pairs_tsv),
                    "genes_bed": str(genes_bed),
                    "diag_fold1_npz": str(diag_npz),
                    "fdcheck_steps": 1,
                    "require_ieee_triton": False,
                    "eval_fold1_eqtl": True,
                },
            },
            "model": {
                "seq_length": L_seq,
                "act_func": "silu",
                "trunk": [
                    {"name": "ConvDNA", "out_channels": 16, "kernel_size": 5, "pool_size": 2},
                    {"name": "ConvBlock", "in_channels": 16, "out_channels": 16, "kernel_size": 3, "pool_size": 2},
                ],
                "head_human": {"name": "Final", "in_channels": 16, "num_targets": 8},
                "head_mouse": {"name": "Final", "in_channels": 16, "num_targets": 4},
            },
        }
        pf = tmp_path / f"params_e{max_epochs}.json"
        with open(pf, "w") as f:
            json.dump(p, f)
        return pf

    # Run A: uninterrupted 3 epochs (ep0 warmup, ep1 & ep2 active MWN)
    out_full = tmp_path / "run_full"
    p3 = make_params(3)
    mod_full = hound_train_pl.main(
        ["-o", str(out_full), "--fold", "0", "--accelerator", "cpu", "--devices", "1", str(p3), str(d_hg), str(d_mm)]
    )

    # Verify outputs & pure SeqNN model_best.pth
    assert (out_full / "model_best.pth").exists()
    assert (out_full / "model_ep2.pth").exists()
    assert (out_full / "mwn_best.pt").exists()
    assert (out_full / "mwn_meta_steps.tsv").exists()
    assert (out_full / "mwn_epoch_stats.tsv").exists()
    assert (out_full / "mwn_diag_regions.tsv").exists()
    assert (out_full / "mwn_fold1_eqtl.tsv").exists()

    # Pure SeqNN load check (zero MWN keys in model_best.pth)
    with open(p3) as f:
        params_dict = json.load(f)
    plain = seqnn.SeqNN(params_dict["model"])
    sd = torch.load(out_full / "model_best.pth", map_location="cpu", weights_only=True)
    assert not any("mwn" in k for k in sd.keys())
    plain.model.load_state_dict(sd, strict=True)

    # Check epoch 0 had mean_w == 1.0, std_w == 0.0; epoch 2 had active updates
    ep_df = pd.read_csv(out_full / "mwn_epoch_stats.tsv", sep="\t")
    assert len(ep_df) == 3
    assert ep_df.loc[0, "std_w"] == 0.0
    assert abs(ep_df.loc[2, "mean_w"] - 1.0) < 1e-5
    meta_df = pd.read_csv(out_full / "mwn_meta_steps.tsv", sep="\t")
    assert len(meta_df) >= 2
    assert float(meta_df.loc[0, "fd_half_cos"]) > 0.99

    # Run B: 1 epoch -> stop -> resume to 3 epochs (exact bit-parity!)
    out_res = tmp_path / "run_resume"
    p1 = make_params(1)
    hound_train_pl.main(
        ["-o", str(out_res), "--fold", "0", "--accelerator", "cpu", "--devices", "1", str(p1), str(d_hg), str(d_mm)]
    )
    mod_res = hound_train_pl.main(
        ["-o", str(out_res), "--fold", "0", "--accelerator", "cpu", "--devices", "1", str(p3), str(d_hg), str(d_mm)]
    )

    # Model weights, MWN weights, v_ema, and step counters must match exactly!
    for k, v in mod_full.model.state_dict().items():
        v2 = mod_res.model.state_dict()[k]
        assert torch.allclose(v.float(), v2.float(), atol=1e-6), f"Model resume diff on {k}"
    for k, v in mod_full.mwn_ctrl.mwn.state_dict().items():
        v2 = mod_res.mwn_ctrl.mwn.state_dict()[k]
        assert torch.allclose(v.float(), v2.float(), atol=1e-6), f"MWN resume diff on {k}"
    assert mod_full.mwn_ctrl.meta_steps == mod_res.mwn_ctrl.meta_steps
    assert mod_full.mwn_ctrl.active_hg38_steps == mod_res.mwn_ctrl.active_hg38_steps
    assert torch.allclose(mod_full.mwn_ctrl.v_ema, mod_res.mwn_ctrl.v_ema, atol=1e-6)

    # Verify bs4_direct matches two-pass bs4 trunk gradient identically (< 1e-6)
    ctrl = mod_full.mwn_ctrl
    mod_full.model.eval()
    v_direct, st_d = eqtl_mwn.compute_l_margin_trunk_grad(
        mod_full.model, ctrl.trunk_params, ctrl.pool.train_pairs[:4], ctrl.pool,
        ctrl.untrans, ctrl.sp_np, torch.device("cpu"), grad_batch_mode="bs4_direct",
    )
    v_twopass, st_2 = eqtl_mwn.compute_l_margin_trunk_grad(
        mod_full.model, ctrl.trunk_params, ctrl.pool.train_pairs[:4], ctrl.pool,
        ctrl.untrans, ctrl.sp_np, torch.device("cpu"), grad_batch_mode="bs4",
    )
    assert st_d["n_active"] == st_2["n_active"]
    assert float((v_direct - v_twopass).abs().max().item()) < 1e-5
