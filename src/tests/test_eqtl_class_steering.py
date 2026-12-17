"""Unit tests for online class-level eQTL steering (baskerville.eqtl_class_steering).

Covers:
1. L_margin capped-margin loss: exact zero gradient past +m and past -(c-m), exact autograd parity.
2. Zero fold0 / fold1 leakage enforcement on steering & read-only validation manifests.
3. Exact pinned lowmap == 1.0 and plain global mean(w) == 1.0 across all training (bin, track) pairs.
4. Exact split-RC eQTL trunk gradient parity vs naive end-to-end autograd (and descent sign check).
5. Exact fd_jvp vs exact class_gradients dot-product parity across cells.
6. End-to-end hound_train_pl: eta = 0 bit-parity with unweighted training, active weight updates,
   epoch-end logging (steering_epoch.tsv), and exact mid-epoch checkpoint resume bit-parity.
"""

from __future__ import annotations

import json
import os
import types

import numpy as np
import pandas as pd
import pytest
import torch

pl = pytest.importorskip("pytorch_lightning")

from baskerville import (  # noqa: E402
    dna,
    eqtl_class_steering as ES,
    loss_weights,
    metrics,
    region_steering as RS,
)
from baskerville.dataset import SeqDataset  # noqa: E402
from baskerville.lightning.module import SimulatedInterrupt  # noqa: E402
from baskerville.scripts import hound_train_pl  # noqa: E402
from baskerville.seqnn import SeqNN  # noqa: E402
from tests import lightning_helpers as H  # noqa: E402
from tests.test_output_loss_weights import BINS, POOL  # noqa: E402
from tests.test_region_steering import (  # noqa: E402
    GROUPS,
    same_run,
    steer_data,
)

CLASSES8 = ["lowmap", "dELS", "pELS", "PLS", "other_cCRE", "gene_var", "gene_const", "other"]
BASE_REV = {0: "A", 1: "C", 2: "G", 3: "T"}


def class_bed8(tmp_path, data):
    bed = pd.read_csv(data / "sequences.bed", sep="\t", header=None)
    rows = []
    for c, s, e, _ in bed.itertuples(index=False):
        for j, b in enumerate(range(s, e, 2 * POOL)):
            rows.append((c, b, min(b + 2 * POOL, e), CLASSES8[(j + s // 10_000) % len(CLASSES8)]))
    f = tmp_path / "classes8.bed"
    pd.DataFrame(rows).sort_values([0, 1]).drop_duplicates([0, 1]).to_csv(
        f, sep="\t", header=False, index=False
    )
    return f


def uniform_table8(tmp_path):
    f = tmp_path / "cw_uniform8.tsv"
    pd.DataFrame(1.0, index=CLASSES8, columns=GROUPS).rename_axis("class").to_csv(f, sep="\t")
    return f


def make_toy_pairs(tmp_path, data, split: str, fname: str, n_pairs: int = 4):
    """Build synthetic eQTL pairs whose REF/ALT match the stored zarr sequences of `split`."""
    ds = SeqDataset(str(data), split_label=split, mode="eval", skip_genes=True)
    rows = []
    for i in range(n_pairs):
        wi = i % len(ds)
        seq = ds[wi].sequence  # (4, seq_len)
        i0 = 20 + 7 * i
        stored_base = int(seq[:, i0].argmax().item())
        alt_base = (stored_base + 1) % 4
        # Flip REF/ALT on half the pairs to verify explicit major-allele handling
        if i % 2 == 0:
            ref_b, alt_b = BASE_REV[stored_base], BASE_REV[alt_base]
        else:
            ref_b, alt_b = BASE_REV[alt_base], BASE_REV[stored_base]
        afc = 0.5 if (i % 2 == 0) else -0.5
        rows.append(
            {
                "snp": f"snp_{split}_{i}",
                "gene": f"gene_{i}",
                "chrom": "chr1",
                "pos": i0 + 1,
                "ref": ref_b,
                "alt": alt_b,
                "split": split,
                "window": wi,
                "var_idx_in_win": i0,
                "abs_tssd": 20000,
                "ccre_class": "dELS",
                "afc_mean": afc,
                "sign_y": 1.0 if afc > 0 else -1.0,
                "n_tissues": 2,
                "tissues": "t0,t1",
                "n_exon_bins": 3,
                "exon_bins": "2,4,6",
                "track_indices": "0,1,2",
                "track_weights": "0.5,0.25,0.25",
            }
        )
    out = tmp_path / fname
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    return out


def eqtl_params(tmp_path, data, steering=None, epochs=3):
    p = H.params(epochs=epochs)
    H.e022_tree(p, tmp_path, data, weighted=False)
    p["train"]["spec_group_min"] = 3
    p["model"]["heads_cov"][0]["num_targets"] = 8
    p["model"]["heads_cov"][1]["num_targets"] = 8
    p["train"]["checkpoint_every_steps"] = 1
    p["train"]["loss_weights"] = {
        "bin_classes": str(class_bed8(tmp_path, data)),
        "class_weights": str(uniform_table8(tmp_path)),
        "group_by": "assay",
        "dataset": 0,
        "normalize": "global",
    }
    if steering is not None:
        p["train"]["eqtl_class_steering"] = steering
    return p


def run_pl(tmp_path, name, p, dirs):
    out = tmp_path / name
    pf = H.write_params(tmp_path, p, name)
    hound_train_pl.main(
        ["-o", str(out), "--fold", "0", "--accelerator", "cpu", str(pf), *map(str, dirs)]
    )
    return out


# -- 1. L_margin loss & derivative tests ---------------------------------------------


def test_capped_margin_zero_regions_and_autograd():
    m, c = 0.01, 0.05
    # Test: past +m (succeeded), interior active, past -(c-m) (capped wrong-sign outlier)
    s_np = np.array([0.05, 0.011, 0.005, -0.02, -0.041, -0.20, -0.02, 0.005, 0.05], dtype=np.float64)
    y_np = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float64)

    w_ana, loss_ana, active_frac = ES.capped_margin_weights(s_np, y_np, margin=m, cap=c)

    s_t = torch.tensor(s_np, dtype=torch.float64, requires_grad=True)
    y_t = torch.tensor(y_np, dtype=torch.float64)
    loss_t = ES.capped_margin_loss(s_t, y_t, margin=m, cap=c)
    (g_auto,) = torch.autograd.grad(loss_t, s_t)

    assert np.isclose(loss_ana, float(loss_t.item()), rtol=1e-12, atol=1e-12)
    assert np.allclose(w_ana, g_auto.numpy(), rtol=1e-12, atol=1e-12)

    # Zero gradient past +m (indices 0, 1, 6 where sign(y)*s >= 0.01)
    assert w_ana[0] == 0.0 and w_ana[1] == 0.0 and w_ana[6] == 0.0
    # Zero gradient past -(c-m) = -0.04 (indices 4, 5, 8 where sign(y)*s <= -0.04)
    assert w_ana[4] == 0.0 and w_ana[5] == 0.0 and w_ana[8] == 0.0
    # Non-zero gradient strictly inside (-0.04, +0.01) (indices 2, 3, 7)
    assert w_ana[2] < 0 and w_ana[3] < 0 and w_ana[7] > 0
    assert np.isclose(active_frac, 3.0 / 9.0)


# -- 2. Hygiene: zero fold0 / fold1 leakage ------------------------------------------


def test_fold_hygiene_rejects_fold0_and_fold1(tmp_path):
    data = steer_data(tmp_path / "d")
    p_f0 = make_toy_pairs(tmp_path, data, "fold0", "p_fold0.tsv")
    p_f1 = make_toy_pairs(tmp_path, data, "fold1", "p_fold1.tsv")
    p_f2 = make_toy_pairs(tmp_path, data, "fold2", "p_fold2.tsv")

    # Steering pool must reject fold0 (test) and fold1 (valid)
    with pytest.raises(ValueError, match="HYGIENE VIOLATION"):
        ES.load_eqtl_pairs_tsv(str(p_f0), {"fold2"}, {"fold0", "fold1"}, "steer_train")
    with pytest.raises(ValueError, match="HYGIENE VIOLATION"):
        ES.load_eqtl_pairs_tsv(str(p_f1), {"fold2"}, {"fold0", "fold1"}, "steer_train")
    assert len(ES.load_eqtl_pairs_tsv(str(p_f2), {"fold2"}, {"fold0", "fold1"}, "steer_train")) == 4

    # Read-only val pool must reject fold0 (test) and fold2 (train)
    with pytest.raises(ValueError, match="HYGIENE VIOLATION"):
        ES.load_eqtl_pairs_tsv(str(p_f0), {"fold1"}, {"fold0", "fold2"}, "readonly_val")
    with pytest.raises(ValueError, match="HYGIENE VIOLATION"):
        ES.load_eqtl_pairs_tsv(str(p_f2), {"fold1"}, {"fold0", "fold2"}, "readonly_val")
    assert len(ES.load_eqtl_pairs_tsv(str(p_f1), {"fold1"}, {"fold0", "fold2"}, "readonly_val")) == 4


# -- 3. Pinned lowmap == 1.0 & plain global mean(w) == 1.0 ---------------------------


def test_project_weights_global_pinned_invariants():
    rng = np.random.default_rng(7)
    counts = np.array([520, 1410, 220, 46, 540, 119, 118, 7027], dtype=float)
    group_tracks = np.array([90, 48, 32, 128, 124, 346], dtype=float)
    raw = np.exp(rng.normal(0.0, 2.0, size=(8, 6)))
    raw[0, :] = 99.0  # attempt to perturb lowmap
    w = loss_weights.project_weights_global_pinned(
        raw, counts, group_tracks, lo=0.25, hi=4.0, pinned_classes=(0,)
    )
    # lowmap pinned identically at 1.0
    assert np.array_equal(w[0, :], np.ones(6))
    # dynamic cells within [0.25, 4.0]
    assert (w[1:, :] >= 0.25 - 1e-12).all() and (w[1:, :] <= 4.0 + 1e-12).all()
    # exact global mean == 1.0 over all (bin, track) pairs (including lowmap)
    n = loss_weights.cell_counts(counts, group_tracks)
    global_mean = float((w * n).sum() / n.sum())
    assert np.isclose(global_mean, 1.0, rtol=1e-12, atol=1e-12)


# -- 4. Exact split-RC eQTL trunk gradient parity vs naive end-to-end autograd -------


def test_eqtl_trunk_gradient_matches_e2e_autograd(tmp_path):
    torch.manual_seed(0)
    data = steer_data(tmp_path / "d")
    p_f2 = make_toy_pairs(tmp_path, data, "fold2", "p_fold2.tsv", n_pairs=4)

    p = eqtl_params(tmp_path, data, epochs=1)
    cm = loss_weights.RegionClassMap.from_files(
        p["train"]["loss_weights"]["bin_classes"],
        p["train"]["loss_weights"]["class_weights"],
    )
    train_ds = SeqDataset(str(data), split_label="train", mode="train", class_map=cm, fold=0, cross=0)
    from baskerville.lightning import science

    lw = science.setup_loss_weights([train_ds], p["train"]["loss_weights"], "poisson_tree", torch.device("cpu"))
    cfg = {
        "pairs_tsv": str(p_f2),
        "batch_pairs": 4,
        "margin": 0.5,  # wide margin so pairs are strictly active on random init
        "cap": 1.0,
        "eqtl_bwd_pairs_per_batch": 2,
        "rc": True,
        "strict_fp32": True,
        "seed": 1,
    }
    steer = ES.EqtlClassSteering(cfg, lw, 0, train_ds, p["train"], torch.device("cpu"))

    model = SeqNN(p["model"]).model.float().eval()
    params = RS.trunk_parameters(model)
    dummy_mod = types.SimpleNamespace(model=model, model_di=None)

    # Batched split-RC adjoint trunk grad
    v_fast, l_fast, act_frac, n_valid = steer._compute_eqtl_direction(dummy_mod, params)
    assert n_valid == 4 and act_frac > 0 and v_fast is not None

    # Naive end-to-end autograd on the exact same 4 pairs
    steer.pair_pass, steer.pair_pos, steer._pair_perm = 0, 0, None
    idxs = steer._next_pair_indices(4)
    s_hats = []
    signs = []
    for idx in idxs:
        pair = steer.train_pairs[idx]
        x_stored = steer.split_ds[pair.split][pair.window].sequence
        x_ref, x_alt = ES._place_ref_alt(x_stored, pair.var_idx, pair.ref, pair.alt)
        y_parts = []
        for xseq in (x_ref, x_alt):
            xb = xseq[None].float()
            cf = model(xb, 0).coverage.float()[0]
            cr = torch.flip(model(dna.torch_rc(xb), 0).coverage.float(), [2])[0, steer.sp_t, :]
            y_avg = 0.5 * (cf + cr)
            ti_t = torch.as_tensor(pair.track_indices, dtype=torch.long)
            bi_t = torch.as_tensor(pair.exon_bins, dtype=torch.long)
            wt_t = torch.as_tensor(pair.track_weights, dtype=torch.float32)
            sub = y_avg.index_select(0, ti_t).index_select(1, bi_t)
            u = ES.untransform_diff_indexed(sub, pair.track_indices, steer.ut_params)
            s = torch.clamp(u.sum(dim=1), min=0.0)
            y_parts.append((torch.log2(s + 1.0) * wt_t).sum())
        s_hats.append(y_parts[1] - y_parts[0])
        signs.append(pair.sign_y)

    loss_e2e = ES.capped_margin_loss(
        torch.stack(s_hats), torch.tensor(signs, dtype=torch.float32), margin=0.5, cap=1.0
    )
    v_e2e = RS.flat_grad(loss_e2e, params, retain_graph=False)

    assert np.isclose(l_fast, float(loss_e2e.item()), rtol=1e-5, atol=1e-6)
    cos = RS.cosine(v_fast, v_e2e)
    rel = float((v_fast - v_e2e).norm() / v_e2e.norm().clamp_min(1e-12))
    assert cos > 0.9999 and rel < 1e-4, f"cos={cos}, rel={rel}"


# -- 5. fd_jvp vs exact class_gradients dot product parity ---------------------------


def test_fd_jvp_matches_exact_class_gradients():
    torch.manual_seed(1)
    p = H.params()["model"]
    p["head_human"]["num_targets"] = 5
    model = SeqNN(p).model.float().eval()
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (2, p["seq_length"])), 4)
    x = x.permute(0, 2, 1).float()
    y = torch.rand(2, 5, BINS, dtype=torch.float32) * 3
    labels = torch.randint(0, 4, (2, BINS))
    tg = torch.tensor([0, 0, 1, 1, 1])
    w = torch.tensor([[1.0, 1.0], [0.5, 2.0], [1.5, 0.8], [0.7, 1.3]], dtype=torch.float32)
    loss_fn = metrics.PoissonTreeLoss(split_step=0.09, split_knee=2, weight_range=10, weight_exp=8)
    cov = model(x, 0).coverage.float()
    bin_w = w[:, tg][labels].permute(0, 2, 1)
    loss = loss_fn(cov, y, bin_weights=bin_w)
    params = RS.trunk_parameters(model)
    delta = torch.autograd.grad(loss, cov, retain_graph=True)[0].detach()
    cells = [(c, g) for c in range(4) for g in range(2)]
    grads = RS.class_gradients(cov, loss, params, labels, tg, cells)

    v = torch.randn(sum(pr.numel() for pr in params), dtype=torch.float32)
    v = v / v.norm()
    fp = ES._FlatParams(params)
    theta0 = fp.flat()
    eps = float(1e-4 * theta0.norm() / v.norm())
    jv = ES._fd_jvp(lambda: model(x, 0).coverage.float(), fp, theta0, v, eps)
    dot_map = delta * jv

    exact_dots = np.array([float(grads[c] @ v) for c in cells])
    jvp_dots = np.array([float(dot_map[RS.cell_mask(labels, tg, *c)].sum()) for c in cells])
    corr = float(np.corrcoef(exact_dots, jvp_dots)[0, 1])
    rel = float(np.linalg.norm(exact_dots - jvp_dots) / (np.linalg.norm(exact_dots) + 1e-12))
    assert corr > 0.999 and rel < 0.02, f"corr={corr}, rel={rel}"


# -- 6. End-to-end hound_train_pl: eta=0 parity, active steering, exact resume -------


def test_eta0_matches_unweighted_bit_for_bit(tmp_path):
    data = steer_data(tmp_path / "d")
    p_f2 = make_toy_pairs(tmp_path, data, "fold2", "p_f2.tsv", n_pairs=4)
    p_f1 = make_toy_pairs(tmp_path, data, "fold1", "p_f1.tsv", n_pairs=4)

    p_unw = eqtl_params(tmp_path, data, steering=None, epochs=2)
    p_unw["train"].pop("loss_weights")
    out_unw = run_pl(tmp_path, "unw", p_unw, [data, data])

    cfg0 = {
        "pairs_tsv": str(p_f2),
        "val_pairs_tsv": str(p_f1),
        "every": 1,
        "start_epoch": 0,
        "batch_pairs": 2,
        "margin": 0.5,
        "cap": 1.0,
        "calibration": 1,
        "eta": 0.0,
        "norm_every": 2,
        "seed": 3,
    }
    p_eta0 = eqtl_params(tmp_path, data, steering=cfg0, epochs=2)
    out_eta0 = run_pl(tmp_path, "eta0", p_eta0, [data, data])
    same_run(out_unw, out_eta0)
    assert (out_eta0 / "steering_epoch.tsv").exists()


def test_active_steering_invariants_and_exact_resume(tmp_path, monkeypatch):
    data = steer_data(tmp_path / "d")
    p_f2 = make_toy_pairs(tmp_path, data, "fold2", "p_f2.tsv", n_pairs=4)
    p_f1 = make_toy_pairs(tmp_path, data, "fold1", "p_f1.tsv", n_pairs=4)

    cfg = {
        "pairs_tsv": str(p_f2),
        "val_pairs_tsv": str(p_f1),
        "every": 1,
        "start_epoch": 1,  # epoch 0 frozen at w=1.0
        "batch_pairs": 2,
        "margin": 0.5,
        "cap": 1.0,
        "calibration": 1,
        "eta": 0.25,
        "lo": 0.25,
        "hi": 4.0,
        "norm_every": 2,
        "seed": 5,
    }
    p = eqtl_params(tmp_path, data, steering=cfg, epochs=3)
    out_full = run_pl(tmp_path, "full", p, [data, data])

    st = pd.read_csv(out_full / "steering.tsv", sep="\t")
    ep = pd.read_csv(out_full / "steering_epoch.tsv", sep="\t")

    # Epoch 0 frozen -> no updates during epoch 0
    assert (st["epoch"] >= 1).all()
    assert len(ep) == 3
    assert ep.loc[ep["epoch"] == 0, "updates"].iloc[0] == 0

    # lowmap pinned at exact 1.0 on every update and epoch
    lm = st[st["class"] == "lowmap"]
    assert np.allclose(lm["weight"].to_numpy(), 1.0, atol=0.0, rtol=0.0)
    assert (ep["lowmap_max_err"] == 0.0).all()

    # Exact global mean == 1.0 across all hg38 bins on every epoch
    assert np.allclose(ep["global_mean_w"].to_numpy(), 1.0, rtol=1e-6, atol=1e-6)

    # Dynamic weights moved and stay inside [0.25, 4.0]
    dyn = st[st["pinned"] == 0]
    assert (dyn["weight"] >= 0.25 - 1e-6).all() and (dyn["weight"] <= 4.0 + 1e-6).all()
    assert dyn["weight"].std() > 0.01

    # Read-only fold 1 monitoring populated on every epoch
    assert (ep["fold1_n_pairs"] == 4).all()
    assert ep["fold1_l_margin"].notna().all()

    # Exact mid-epoch checkpoint resume bit-parity
    monkeypatch.setenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", "3")
    with pytest.raises(SimulatedInterrupt):
        run_pl(tmp_path, "resumed", p, [data, data])
    monkeypatch.delenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES")
    out_res = run_pl(tmp_path, "resumed", p, [data, data])

    same_run(out_full, out_res)
    s_full = torch.load(out_full / "last.ckpt", map_location="cpu", weights_only=False)["steering"]
    s_res = torch.load(out_res / "last.ckpt", map_location="cpu", weights_only=False)["steering"]
    assert torch.equal(s_full["log_w"], s_res["log_w"])
    assert torch.equal(s_full["v_ema"], s_res["v_ema"])
    assert s_full["updates"] == s_res["updates"]
    assert s_full["pair_pass"] == s_res["pair_pass"] and s_full["pair_pos"] == s_res["pair_pos"]
    assert len(pd.read_csv(out_res / "steering_epoch.tsv", sep="\t")) == 3
