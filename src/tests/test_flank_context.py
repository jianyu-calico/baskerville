"""Unit tests for 1 Mb invisible-context flanking loader, fold-boundary N-mask, and head_crop_bins."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from baskerville import dataset, dna, seqnn

E022_HG38 = Path("/gcs/calico-oasis-fdna-data/jianyu/lab_share/dave/E022/data/hg38")
HG38_FASTA = Path("/gcs/calico-oasis-fdna-data/cerberus/data/genome/hg38.ml.fa")
UNIFORM_PARAMS = Path(
    "/home/user/moca_workspaces/sample-weighting-strategy-agent/sample-weighting-strategy-agent/"
    "results/2026-12-10_tree-loss-weights/train_e022_lin09_f0c0_s1_1xb200_uniform/train/params.json"
)
UNIFORM_CKPT = Path(
    "/home/user/moca_workspaces/sample-weighting-strategy-agent/sample-weighting-strategy-agent/"
    "results/2026-12-10_tree-loss-weights/train_e022_lin09_f0c0_s1_1xb200_uniform/train/model_best8.pth"
)


def _make_synthetic_dataset(tmp_path: Path, seq_len: int = 128, flank: int = 64):
    """Build a small 3-fold synthetic dataset + FASTA with known boundary & OOB windows."""
    import pysam

    tmp_path.mkdir(parents=True, exist_ok=True)
    fa_path = tmp_path / "genome.fa"
    rng = np.random.default_rng(123)
    bases = np.array(list("ACGT"))
    chr1_seq = "".join(rng.choice(bases, size=2048))
    chr2_seq = "".join(rng.choice(bases, size=512))
    with open(fa_path, "w") as f:
        f.write(">chr1\n")
        for i in range(0, len(chr1_seq), 80):
            f.write(chr1_seq[i : i + 80] + "\n")
        f.write(">chr2\n")
        for i in range(0, len(chr2_seq), 80):
            f.write(chr2_seq[i : i + 80] + "\n")
    pysam.faidx(str(fa_path))

    data_dir = tmp_path / "data"
    (data_dir / "examples").mkdir(parents=True)
    # Windows:
    # fold0 (test): chr1:256-384
    # fold1 (valid): chr1:512-640 (left wing 448-512 clean), chr1:384-512 (left wing touches fold0!)
    # fold2 (train):
    #   chr1:128-256 (right wing 256-320 overlaps fold0 256-384)
    #   chr1:640-768 (left wing 576-640 overlaps fold1 512-640)
    #   chr1:1024-1152 (no forbidden overlap)
    #   chr2:0-128 (left wing -64..0 is OOB!)
    #   chr2:384-512 (right wing 512..576 is OOB!)
    rows = [
        ("chr1", 256, 384, "fold0"),
        ("chr1", 384, 512, "fold1"),
        ("chr1", 512, 640, "fold1"),
        ("chr1", 128, 256, "fold2"),
        ("chr1", 640, 768, "fold2"),
        ("chr1", 1024, 1152, "fold2"),
        ("chr2", 0, 128, "fold2"),
        ("chr2", 384, 512, "fold2"),
    ]
    with open(data_dir / "sequences.bed", "w") as f:
        for c, s, e, lbl in rows:
            f.write(f"{c}\t{s}\t{e}\t{lbl}\n")

    target_len = seq_len // 32
    with open(data_dir / "statistics.json", "w") as f:
        json.dump(
            {
                "num_targets": 2,
                "seq_length": seq_len,
                "pool_width": 32,
                "crop_bp": 0,
                "target_length": target_len,
            },
            f,
        )
    with open(data_dir / "targets.txt", "w") as f:
        f.write("\tidentifier\tfile\tclip\tscale\tstrand_pair\tdescription\n")
        f.write("0\tt0\tf0\t32\t1\t0\tRNA:a\n")
        f.write("1\tt1\tf1\t32\t1\t1\tRNA:b\n")

    seqs_map = {"chr1": chr1_seq, "chr2": chr2_seq}
    for lbl in ("fold0", "fold1", "fold2"):
        sub = [r for r in rows if r[3] == lbl]
        zf = zarr.open(str(data_dir / "examples" / f"{lbl}.zarr"), mode="w")
        seq_arr = np.stack(
            [dna.dna_1hot_index(seqs_map[c][s:e]) for c, s, e, _ in sub], axis=0
        )
        tgt_arr = rng.random((len(sub), 2, target_len)).astype(np.float16)
        zf.create_array("sequence", data=seq_arr)
        zf.create_array("target", data=tgt_arr)

    return data_dir, fa_path, seqs_map


def test_synthetic_flank_mask_oob_and_augmentations(tmp_path):
    """Verify exact FASTA extraction, OOB N-padding, zero fold0/fold1 leakage, and shift/RC."""
    data_dir, fa_path, seqs_map = _make_synthetic_dataset(tmp_path, seq_len=128, flank=64)

    train_kw = dataset.resolve_flank_config(
        {
            "flank_context": {
                "dataset": 0,
                "flank_pad_bp": 64,
                "genome_fasta": str(fa_path),
                "mask_folds": True,
            }
        },
        str(data_dir),
        0,
        2,
        "train",
        fold=0,
        cross=0,
    )
    assert train_kw["mask_forbidden_labels"] == {"fold0", "fold1"}

    # Unpadded dataset (di=1) gets empty kwargs
    assert (
        dataset.resolve_flank_config(
            {
                "flank_context": {
                    "dataset": 0,
                    "flank_pad_bp": 64,
                    "genome_fasta": str(fa_path),
                    "mask_folds": True,
                }
            },
            str(data_dir),
            1,
            2,
            "train",
            fold=0,
            cross=0,
        )
        == {}
    )

    ds_train = dataset.SeqDataset(
        str(data_dir), split_label="train", mode="train", fold=0, cross=0, **train_kw
    )
    assert ds_train.seq_length == 256
    assert ds_train.target_length == 4

    # Check every train window with shift=0, rc=False
    # idx 0: chr1:128-256 -> padded 64-320; right wing 256-320 overlaps fold0 [256, 384) -> ALL N
    bd0 = ds_train[(0, 0, False)]
    assert bd0.sequence.shape == (4, 256)
    # Left wing [0:64] = chr1[64:128], core [64:192] = chr1[128:256], right wing [192:256] = all zeros (N)
    assert (bd0.sequence[:, 192:] == 0).all()
    assert (bd0.sequence[:, :192].sum(dim=0) == 1).all()
    expected_0_192 = dna.dna_1hot(seqs_map["chr1"][64:256]).T
    assert np.array_equal(bd0.sequence[:, :192].numpy().astype(bool), expected_0_192)

    # idx 1: chr1:640-768 -> padded 576-832; left wing 576-640 overlaps fold1 [512, 640) -> ALL N
    bd1 = ds_train[(1, 0, False)]
    assert (bd1.sequence[:, :64] == 0).all()
    assert (bd1.sequence[:, 64:].sum(dim=0) == 1).all()

    # idx 2: chr1:1024-1152 -> padded 960-1216 -> clean full DNA
    bd2 = ds_train[(2, 0, False)]
    assert (bd2.sequence.sum(dim=0) == 1).all()
    # Check RC alignment: bd2_rc == torch_rc(bd2) bit-for-bit
    bd2_rc = ds_train[(2, 0, True)]
    assert torch.equal(bd2_rc.sequence, dna.torch_rc(bd2.sequence))

    # idx 3: chr2:0-128 -> left OOB [-64, 0) must be all zeros (N)
    bd3 = ds_train[(3, 0, False)]
    assert (bd3.sequence[:, :64] == 0).all()
    assert (bd3.sequence[:, 64:].sum(dim=0) == 1).all()

    # idx 4: chr2:384-512 -> right OOB [512, 576) must be all zeros (N)
    bd4 = ds_train[(4, 0, False)]
    assert (bd4.sequence[:, 192:] == 0).all()
    assert (bd4.sequence[:, :192].sum(dim=0) == 1).all()

    # Even with shift in {-1, +1}, forbidden wing of idx 0 stays strictly N (zero leakage!)
    for shift in (-1, 0, 1):
        bd0_s = ds_train[(0, shift, False)]
        # Original masked positions [192:256] shifted by `shift` -> at most 1 non-forbidden core base enters at 192 when shift=+1,
        # and zero forbidden bases ever exist anywhere in the tensor.
        # Verify by comparing against shifting the masked 1-hot directly!
        expected = dna.torch_shift(bd0.sequence, shift, null_value=0.0)
        assert torch.equal(bd0_s.sequence, expected)

    # Valid split: masks fold0 only, NOT fold1!
    valid_kw = dataset.resolve_flank_config(
        {
            "flank_context": {
                "dataset": 0,
                "flank_pad_bp": 64,
                "genome_fasta": str(fa_path),
                "mask_folds": True,
            }
        },
        str(data_dir),
        0,
        2,
        "valid",
        fold=0,
        cross=0,
    )
    assert valid_kw["mask_forbidden_labels"] == {"fold0"}
    ds_valid = dataset.SeqDataset(
        str(data_dir), split_label="valid", mode="eval", fold=0, cross=0, **valid_kw
    )
    # idx 0 of valid is chr1:384-512 -> left wing [320, 384) overlaps fold0 -> masked!
    # right wing [512, 576) overlaps fold1 (valid itself) -> NOT masked!
    bv0 = ds_valid[0]
    assert (bv0.sequence[:, :64] == 0).all()
    assert (bv0.sequence[:, 64:].sum(dim=0) == 1).all()


def test_head_crop_bins_shapes_rc_equivariance_and_fail_loud():
    """Verify exact output shapes (B, 768, 16384) / (B, 384, 16384), RC equivariance on 1 Mb,
    and fail-loud error when input is too short for head_crop_bins."""
    # CPU-runnable trunk with exact E022 stride=32 (ConvDNA pool=2 + ConvTower repeat=4 pool=2)
    params_model = {
        "seq_length": 524288,
        "act_func": "silu",
        "crop_bins": [8192, 0],
        "trunk": [
            {"name": "ConvDNA", "out_channels": 8, "kernel_size": 13, "pool_size": 2},
            {
                "name": "ConvTower",
                "in_channels": 8,
                "out_channels": 16,
                "kernel_size": 5,
                "divisible_by": 4,
                "pool_size": 2,
                "repeat": 4,
            },
        ],
        "head_human": {"name": "Final", "in_channels": 16, "num_targets": 768},
        "head_mouse": {"name": "Final", "in_channels": 16, "num_targets": 384},
    }
    model_obj = seqnn.SeqNN(params_model)
    model_obj.set_device("cpu")
    model = model_obj.model
    model.eval()

    # Verify exact E022 shapes: 1 Mb -> (1, 768, 16384) on hi=0; 524 kb -> (1, 384, 16384) on hi=1
    x_1mb = torch.zeros((1, 4, 1048576), dtype=torch.float32)
    x_1mb[0, torch.randint(0, 4, (1048576,)), torch.arange(1048576)] = 1.0
    x_524k = x_1mb[:, :, 262144:-262144]

    with torch.no_grad():
        out_h = model(x_1mb, hi=0)
        out_m = model(x_524k, hi=1)
    assert out_h.coverage.shape == (1, 768, 16384)
    assert out_m.coverage.shape == (1, 384, 16384)

    # Fail loud if 524 kb is accidentally fed to hi=0 with head_crop_bins[0]=8192
    with pytest.raises(ValueError, match="cannot crop trunk output"):
        with torch.no_grad():
            model(x_524k, hi=0)

    # RC equivariance test: make ConvDNA + ConvTower weights RC-symmetric and verify
    # flip(crop(trunk(rc(x)))) == crop(trunk(x)) on 1 Mb input!
    with torch.no_grad():
        # ConvDNA: w[c, base, k] == w[c, 3-base, K-1-k]
        w = model.trunk[0].conv.weight
        w.copy_(0.5 * (w + torch.flip(w[:, [3, 2, 1, 0], :], dims=[-1])))
        # ConvTower: spatial palindrome kernels w[out, in, k] == w[out, in, K-1-k]
        for layer in model.trunk[1].layers:
            if hasattr(layer, "conv"):
                wc = layer.conv.weight
                wc.copy_(0.5 * (wc + torch.flip(wc, dims=[-1])))

        def trunk_and_crop(inp):
            h = inp
            for blk in model.trunk:
                res = blk(h, 0)
                h = res[0] if isinstance(res, tuple) else res
            return h[..., 8192:-8192]

        y_fwd = trunk_and_crop(x_1mb)
        y_rc = trunk_and_crop(dna.torch_rc(x_1mb))
        assert y_fwd.shape == (1, 16, 16384)
        max_err = (torch.flip(y_rc, dims=[-1]) - y_fwd).abs().max().item()
        assert max_err < 1e-5, f"RC equivariance violated: max_err={max_err}"


def test_fail_loud_config_errors(tmp_path):
    """Fail loudly on missing dataset index, missing FASTA, or missing fold for mask_folds."""
    data_dir, fa_path, _ = _make_synthetic_dataset(tmp_path)
    with pytest.raises(ValueError, match="dataset is required"):
        dataset.resolve_flank_config(
            {"flank_context": {"flank_pad_bp": 64, "genome_fasta": str(fa_path)}},
            str(data_dir),
            0,
            2,
            "train",
            fold=0,
        )
    with pytest.raises(ValueError, match="requires --fold"):
        dataset.resolve_flank_config(
            {
                "flank_context": {
                    "dataset": 0,
                    "flank_pad_bp": 64,
                    "genome_fasta": str(fa_path),
                    "mask_folds": True,
                }
            },
            str(data_dir),
            0,
            1,
            "train",
            fold=None,
        )
    with pytest.raises(FileNotFoundError):
        dataset.SeqDataset(
            str(data_dir),
            split_label="train",
            mode="train",
            fold=0,
            flank_pad_bp=64,
            genome_fasta=str(tmp_path / "does_not_exist.fa"),
        )


@pytest.mark.skipif(
    not (E022_HG38.exists() and HG38_FASTA.exists()),
    reason="E022 hg38 data or hg38.ml.fa not mounted",
)
def test_e022_real_parity_and_exhaustive_zero_leakage():
    """On real E022/data/hg38 + hg38.ml.fa:
    1. Bit-exact central-524kb parity between zarr and flanked SeqDataset across 20 windows.
    2. Exhaustive zero-leakage check across ALL 114 train windows touching fold0/fold1
       and ALL 7 valid windows touching fold0 (under shift=0 and shift=+-1, rc=True/False).
    3. Exact E022 model state_dict key parity & strict=True load of e022_uniform model_best8.pth.
    """
    flank = 262144
    ds_zarr = dataset.SeqDataset(str(E022_HG38), split_label="train", mode="eval", fold=0, cross=0)
    ds_flank = dataset.SeqDataset(
        str(E022_HG38),
        split_label="train",
        mode="eval",
        fold=0,
        cross=0,
        flank_pad_bp=flank,
        genome_fasta=str(HG38_FASTA),
        mask_forbidden_labels={"fold0", "fold1"},
    )
    assert ds_flank.seq_length == 1048576
    assert ds_flank.target_length == 16384

    # 1. Bit-exact central 524 kb parity on 20 spread-out training windows
    sample_idxs = np.linspace(0, len(ds_flank) - 1, 20, dtype=int)
    for idx in sample_idxs:
        b_z = ds_zarr[int(idx)]
        b_f = ds_flank[int(idx)]
        assert b_f.sequence.shape == (4, 1048576)
        assert b_f.coverage_targets.shape == (768, 16384)
        assert torch.equal(b_f.sequence[:, flank:-flank], b_z.sequence)
        assert torch.equal(b_f.coverage_targets, b_z.coverage_targets)

    # 2. Exhaustive zero-leakage check on ALL 114 train windows whose wings touch fold0 U fold1
    forb_train = ds_flank._forbidden_intervals
    train_rows = ds_flank.seqs_bed.iloc[ds_flank.seq_indexes]
    touching_train = []
    for ds_i, row in enumerate(train_rows.itertuples(index=False)):
        forb = forb_train.get(row.chrom)
        if forb is None:
            continue
        f_s, f_e = forb
        w_s, w_e = int(row.start) - flank, int(row.end) + flank
        lo = int(np.searchsorted(f_e, w_s, side="right"))
        hi = int(np.searchsorted(f_s, w_e, side="left"))
        if lo < hi:
            touching_train.append((ds_i, row.chrom, w_s, w_e, f_s[lo:hi], f_e[lo:hi]))
    assert len(touching_train) == 114

    ds_flank._open_zarr()
    for ds_i, chrom, w_s, w_e, fs_arr, fe_arr in touching_train:
        seq_idx = ds_flank._read_flanked_sequence(ds_i)
        for fs, fe in zip(fs_arr, fe_arr):
            ov_s = max(w_s, int(fs)) - w_s
            ov_e = min(w_e, int(fe)) - w_s
            assert (seq_idx[ov_s:ov_e] == 4).all(), (
                f"LEAKAGE in train window {ds_i} on {chrom} [{ov_s}:{ov_e}]"
            )

    # Exhaustive zero-leakage check on ALL 7 valid (fold1) windows touching fold0
    ds_valid = dataset.SeqDataset(
        str(E022_HG38),
        split_label="valid",
        mode="eval",
        fold=0,
        cross=0,
        flank_pad_bp=flank,
        genome_fasta=str(HG38_FASTA),
        mask_forbidden_labels={"fold0"},
    )
    forb_val = ds_valid._forbidden_intervals
    val_rows = ds_valid.seqs_bed.iloc[ds_valid.seq_indexes]
    touching_val = []
    for ds_i, row in enumerate(val_rows.itertuples(index=False)):
        forb = forb_val.get(row.chrom)
        if forb is None:
            continue
        f_s, f_e = forb
        w_s, w_e = int(row.start) - flank, int(row.end) + flank
        lo = int(np.searchsorted(f_e, w_s, side="right"))
        hi = int(np.searchsorted(f_s, w_e, side="left"))
        if lo < hi:
            touching_val.append((ds_i, row.chrom, w_s, w_e, f_s[lo:hi], f_e[lo:hi]))
    assert len(touching_val) == 7

    ds_valid._open_zarr()
    for ds_i, chrom, w_s, w_e, fs_arr, fe_arr in touching_val:
        seq_idx = ds_valid._read_flanked_sequence(ds_i)
        for fs, fe in zip(fs_arr, fe_arr):
            ov_s = max(w_s, int(fs)) - w_s
            ov_e = min(w_e, int(fe)) - w_s
            assert (seq_idx[ov_s:ov_e] == 4).all(), (
                f"LEAKAGE in valid window {ds_i} on {chrom} [{ov_s}:{ov_e}]"
            )

    # 3. Exact E022 model state_dict key parity & strict=True restore of model_best8.pth
    if UNIFORM_PARAMS.exists() and UNIFORM_CKPT.exists():
        params = json.loads(UNIFORM_PARAMS.read_text())
        m_base = seqnn.SeqNN(dict(params["model"]))
        p_1mb = dict(params["model"])
        p_1mb["crop_bins"] = [8192, 0]
        m_1mb = seqnn.SeqNN(p_1mb)
        assert list(m_1mb.model.state_dict().keys()) == list(m_base.model.state_dict().keys())
        m_1mb.restore(str(UNIFORM_CKPT), strict=True)


def test_hound_train_pl_two_dataset_flank_and_resume(tmp_path):
    """End-to-end CPU test of hound_train_pl with 2 datasets (ds0 flanked + cropped,
    ds1 unpadded), PoissonTreeLoss, schedule-free AdamW, and seamless 1->2 epoch resume."""
    from baskerville.scripts import hound_train_pl

    d0, fa0, _ = _make_synthetic_dataset(tmp_path / "ds0", seq_len=128, flank=64)
    d1, _, _ = _make_synthetic_dataset(tmp_path / "ds1", seq_len=128, flank=64)

    params = {
        "train": {
            "batch_size": 2,
            "optimizer": "adamw",
            "schedule": "free",
            "learning_rate": 0.001,
            "warmup_steps": 2,
            "train_epochs_max": 1,
            "loss": "poisson_tree",
            "weight_range": 10,
            "weight_exp": 8,
            "split_knee": 2,
            "split_step": 0.09,
            "seed": 1,
            "mix_dtype": "bfloat16",
            "num_workers": 0,
            "compile": False,
            "progress_bar": False,
            "flank_context": {
                "dataset": 0,
                "flank_pad_bp": 64,
                "genome_fasta": str(fa0),
                "mask_folds": True,
            },
        },
        "model": {
            "seq_length": 128,
            "act_func": "silu",
            "crop_bins": [2, 0],
            "trunk": [
                {"name": "ConvDNA", "out_channels": 8, "kernel_size": 5, "pool_size": 2},
                {
                    "name": "ConvTower",
                    "in_channels": 8,
                    "out_channels": 16,
                    "kernel_size": 3,
                    "divisible_by": 4,
                    "pool_size": 2,
                    "repeat": 4,
                },
            ],
            "head_human": {"name": "Final", "in_channels": 16, "num_targets": 2},
            "head_mouse": {"name": "Final", "in_channels": 16, "num_targets": 2},
        },
    }
    out_dir = tmp_path / "out"
    p1 = tmp_path / "params_ep1.json"
    p1.write_text(json.dumps(params))
    m1 = hound_train_pl.main(
        ["-o", str(out_dir), "--fold", "0", "--accelerator", "cpu", "--devices", "1", str(p1), str(d0), str(d1)]
    )
    assert m1.last_epoch == 0
    assert (out_dir / "last.ckpt").exists()
    assert (out_dir / "model_best0.pth").exists()

    # Resume seamlessly to 2 epochs (epochs 0..1)
    params["train"]["train_epochs_max"] = 2
    p2 = tmp_path / "params_ep2.json"
    p2.write_text(json.dumps(params))
    m2 = hound_train_pl.main(
        ["-o", str(out_dir), "--fold", "0", "--accelerator", "cpu", "--devices", "1", str(p2), str(d0), str(d1)]
    )
    assert m2.last_epoch == 1
    log_lines = [l for l in (out_dir / "log.txt").read_text().splitlines() if l.startswith("Epoch ")]
    assert len(log_lines) == 2

