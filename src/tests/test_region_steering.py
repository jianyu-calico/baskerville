"""Region steering (baskerville.region_steering): class gradients, global normalization,
targets, valid-fold-only steering, and hound_train_pl runs (uniform table and eta = 0
leave training unchanged bit for bit; resume is exact)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

pl = pytest.importorskip("pytorch_lightning")

from baskerville import loss_weights, metrics, region_steering as RS  # noqa: E402
from baskerville.dataset import SeqDataset, write_target_hist  # noqa: E402
from baskerville.scripts import hound_train_pl  # noqa: E402
from baskerville.seqnn import SeqNN  # noqa: E402
from tests import lightning_helpers as H  # noqa: E402
from tests.test_output_loss_weights import BINS, POOL, make_data  # noqa: E402

CLASSES = ["lowmap", "gene_var", "gene_const", "ccre_var", "ccre_const", "background"]
GROUPS = ["rna", "dnase", "chip"]


def steer_data(root):
    """make_data with 8 tracks: rna in two targets.txt groups (ra: 3, rb: 3,
    unstranded), dnase 1, chip 1; target_hist written (for qmap)."""
    data = make_data(root)
    rng = np.random.default_rng(1)
    T = 8
    for k in range(3):
        g = zarr.open_group(str(data / "examples" / f"fold{k}.zarr"), mode="a")
        n = g["sequence"].shape[0]
        del g["target"]
        g.create_array(
            "target", data=rng.gamma(1.0, 2.0, size=(n, T, BINS)).astype(np.float16)
        )
    pd.DataFrame(
        {
            "identifier": [f"r{i}" for i in range(6)] + ["d", "c"],
            "description": [f"RNA:r{i}" for i in range(6)] + ["DNASE:d", "CHIP:c"],
            "assay": ["rna"] * 6 + ["dnase", "chip"],
            "group": ["ra"] * 3 + ["rb"] * 3 + ["dnase", "chip"],
            "strand_pair": list(range(T)),
            "scale": [1.0] * T,
            "sum_stat": ["sum_sqrt"] * T,
        }
    ).to_csv(data / "targets.txt", sep="\t")
    stats = json.loads((data / "statistics.json").read_text())
    stats["num_targets"] = T
    (data / "statistics.json").write_text(json.dumps(stats))
    write_target_hist(str(data), processes=1)
    return data


def class_bed(tmp_path, data):
    """Every bin of every window gets one of the 6 classes, in runs of 4 bins."""
    bed = pd.read_csv(data / "sequences.bed", sep="\t", header=None)
    rows = []
    for c, s, e, _ in bed.itertuples(index=False):
        for j, b in enumerate(range(s, e, 4 * POOL)):
            rows.append((c, b, min(b + 4 * POOL, e), CLASSES[(j + s // 10_000) % 6]))
    f = tmp_path / "classes.bed"
    pd.DataFrame(rows).sort_values([0, 1]).drop_duplicates([0, 1]).to_csv(
        f, sep="\t", header=False, index=False
    )
    return f


def uniform_table(tmp_path):
    f = tmp_path / "cw_uniform.tsv"
    pd.DataFrame(1.0, index=CLASSES, columns=GROUPS).rename_axis("class").to_csv(
        f, sep="\t"
    )
    return f


def e022_params(tmp_path, data, weights=True, steering=None, epochs=3):
    p = H.params(epochs=epochs)
    H.e022_tree(p, tmp_path, data, weighted=False)
    p["train"]["spec_group_min"] = 3
    p["model"]["heads_cov"][0]["num_targets"] = 8
    p["model"]["heads_cov"][1]["num_targets"] = 8
    p["train"]["checkpoint_every_steps"] = 1
    if weights:
        p["train"]["loss_weights"] = {
            "bin_classes": str(class_bed(tmp_path, data)),
            "class_weights": str(uniform_table(tmp_path)),
            "group_by": "assay",
            "dataset": 0,
            "normalize": "global",
        }
    if steering is not None:
        p["train"]["region_steering"] = steering
    return p


def run(tmp_path, name, p, dirs):
    out = tmp_path / name
    pf = H.write_params(tmp_path, p, name)
    hound_train_pl.main(
        ["-o", str(out), "--fold", "0", "--accelerator", "cpu", str(pf), *map(str, dirs)]
    )
    return out


def same_run(a, b):
    log = lambda o: [  # noqa: E731
        line.split(" - ")[0] for line in (o / "log.txt").read_text().splitlines()
    ]
    assert log(a) == log(b)
    assert (a / "metrics.tsv").read_text() == (b / "metrics.tsv").read_text()
    ma = torch.load(a / "last.ckpt", map_location="cpu", weights_only=False)["model"]
    mb = torch.load(b / "last.ckpt", map_location="cpu", weights_only=False)["model"]
    for k in ma:
        assert torch.equal(ma[k], mb[k]), k


def steer_cfg(target="qmap", **kw):
    cfg = {"target": target, "every": 1, "calibration": 1, "eta": 0.5, "val_batches": 1,
           "rna_groups": ["ra", "rb"], "lo": 0.2, "hi": 5.0, "seed": 3}
    if target == "deviation":
        cfg["deviation"] = {"threshold": [0.5, 0.5], "pseudocount": [0.1, 0.1],
                            "denominators": [1.0, 1.0], "block_bins": 4}
    cfg.update(kw)
    return cfg


# -- pieces ------------------------------------------------------------------------


def test_class_gradients_sum_to_the_full_gradient():
    torch.manual_seed(0)
    p = H.params()["model"]
    p["head_human"]["num_targets"] = 5
    model = SeqNN(p).model.double()
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (2, p["seq_length"])), 4)
    x = x.permute(0, 2, 1).double()
    y = torch.rand(2, 5, BINS, dtype=torch.float64) * 3
    labels = torch.randint(0, 3, (2, BINS))
    tg = torch.tensor([0, 0, 1, 1, 1])
    w = torch.tensor([[1.0, 2.0], [0.5, 1.0], [3.0, 0.2]], dtype=torch.float64)
    loss_fn = metrics.PoissonTreeLoss(split_step=0.09, split_knee=2, weight_range=10, weight_exp=8)
    cov = model(x, 0).coverage
    bin_w = w[:, tg][labels].permute(0, 2, 1)
    loss = loss_fn(cov, y, bin_weights=bin_w)
    params = RS.trunk_parameters(model)
    full = RS.flat_grad(loss, params)
    cells = [(c, g) for c in range(3) for g in range(2)]
    grads = RS.class_gradients(cov, loss, params, labels, tg, cells)
    total = sum(grads.values())
    # the loss runs its bin weights in float32 (as poisson_mn): float32-level agreement
    assert torch.allclose(total, full, rtol=1e-5, atol=1e-7 * full.abs().max())
    assert all(g.norm() > 0 for g in grads.values())


def test_global_normalization_frees_group_shares():
    w = np.array([[10.0, 1.0], [1.0, 1.0], [0.1, 1.0]])
    counts = np.array([10, 20, 70])
    tracks = np.array([3, 1])
    out = loss_weights.normalize_class_weights_global(w, counts, tracks)
    n = loss_weights.cell_counts(counts, tracks)
    assert np.isclose((out * n).sum() / n.sum(), 1.0)
    # one scale for the whole table: the ratio between groups is kept
    assert np.allclose(out / w, out[0, 0] / w[0, 0])
    proj = loss_weights.project_weights_global(w * 50, counts, tracks, 0.2, 5.0)
    assert np.isclose((proj * n).sum() / n.sum(), 1.0)
    assert proj.min() >= 0.2 - 1e-12 and proj.max() <= 5.0 + 1e-12
    col_means = (proj * counts[:, None]).sum(0) / counts.sum()
    assert not np.isclose(col_means[0], col_means[1])  # group shares not fixed to 1


def test_uniform_global_table_is_all_ones(tmp_path):
    data = steer_data(tmp_path / "d")
    ds = H.train_dataset(data, class_map=loss_weights.RegionClassMap.from_files(
        class_bed(tmp_path, data), uniform_table(tmp_path)))
    from baskerville.lightning import science

    lw = science.setup_loss_weights(
        [ds], {"bin_classes": "x", "group_by": "assay", "normalize": "global"},
        "poisson_tree", "cpu",
    )
    assert torch.equal(lw.class_weights[0], torch.ones(6, 3))
    assert list(lw.group_tracks[0]) == [6, 1, 1]


def test_steering_dataset_must_be_the_valid_fold(tmp_path):
    data = steer_data(tmp_path / "d")
    valid = SeqDataset(str(data), "valid", mode="eval", fold=0)
    RS.check_valid_fold(valid)
    for split in ("test", "train"):
        with pytest.raises(ValueError):
            RS.check_valid_fold(SeqDataset(str(data), split, mode="eval", fold=0))


def test_sample_groups_centre_within_each_group(tmp_path):
    data = steer_data(tmp_path / "d")
    df = pd.read_csv(data / "targets.txt", sep="\t", index_col=0)
    groups = RS.sample_groups(df, "rna", ["ra", "rb"])
    assert [g.assay for g in groups] == ["rna:ra", "rna:rb"]
    assert [g.tracks.tolist() for g in groups] == [[0, 1, 2], [3, 4, 5]]
    pw = torch.ones(BINS)
    fn = __import__("baskerville.deviation_loss", fromlist=["x"]).DeviationLoss(
        groups, pw, block_bins=4, pseudocount=1e-6, threshold=0.5)
    y = torch.rand(2, 8, BINS) * 5
    mask = torch.ones(2, BINS, dtype=torch.bool)

    def times(v, k):  # k x the coverage (sum_sqrt, scale 1: c = (v + 1)^2 - 1)
        return torch.sqrt(k * ((v + 1) ** 2 - 1) + 1) - 1

    yh = y.clone()
    yh[:, 0:3] = times(y[:, 0:3], 2.0)  # a common factor within group ra
    yh[:, 3:6] = times(y[:, 3:6], 0.5)  # another within rb: deviations unchanged
    assert fn(yh, y, mask) < 1e-6 * fn(torch.rand(2, 8, BINS) * 5, y, mask)
    yh[:, 0] = times(y[:, 0], 8.0)  # one sample of ra changes: a deviation
    assert fn(yh, y, mask) > 1e-3 * fn(torch.rand(2, 8, BINS) * 5, y, mask)


def test_restricted_qmap_only_sees_rna_tracks(tmp_path):
    data = steer_data(tmp_path / "d")
    ds = SeqDataset(str(data), "train", mode="train", fold=0)
    fn = metrics.QmapCrossTrackLoss(ds.targets_df, ds.target_hist, 10, 8, 1, form="proj")
    fn = RS.restrict_qmap(fn, ["ra", "rb"])
    y = torch.rand(2, 8, BINS) * 3
    yh = (torch.rand(2, 8, BINS) * 3).requires_grad_()
    fn(yh, y).backward()
    per_track = yh.grad.abs().sum((0, 2))
    assert (per_track[:6] > 0).all() and (per_track[6:] == 0).all()


# -- hound_train_pl runs -------------------------------------------------------------


def test_uniform_table_and_eta0_steering_leave_training_unchanged(tmp_path):
    data = steer_data(tmp_path / "q1")
    dirs = [data, steer_data(tmp_path / "q2")]
    plain = run(tmp_path, "plain", e022_params(tmp_path, data, weights=False), dirs)
    uni = run(tmp_path, "uniform", e022_params(tmp_path, data), dirs)
    same_run(plain, uni)
    for target in ("tree", "qmap", "deviation"):
        p = e022_params(tmp_path, data, steering=steer_cfg(target, eta=0.0))
        out = run(tmp_path, f"eta0_{target}", p, dirs)
        same_run(plain, out)
        st = pd.read_csv(out / "steering.tsv", sep="\t")
        assert len(st) > 0 and (st.weight == 1.0).all() and (st.moved == 0).all()
        # class gradients sum to the coverage gradient (bf16 autocast: ~1% rounding;
        # exact in float64, test_class_gradients_sum_to_the_full_gradient)
        assert st.sum_check.max() < 0.03


def fold_rows(data, k):
    return {bytes(s) for s in zarr.open(str(data / "examples" / f"fold{k}.zarr"))["sequence"][:]}


def test_steering_reads_only_the_valid_fold_and_keeps_weights_normalized(tmp_path, monkeypatch):
    data = steer_data(tmp_path / "q1")
    dirs = [data, steer_data(tmp_path / "q2")]
    seen = []
    orig = RS.RegionSteering.val_batch

    def spy(self, batch_size):
        bd, idx = orig(self, batch_size)
        seen.extend(bytes(s) for s in bd.sequence.argmax(1).to(torch.uint8).numpy())
        return bd, idx

    monkeypatch.setattr(RS.RegionSteering, "val_batch", spy)
    p = e022_params(tmp_path, data, steering=steer_cfg("deviation"))
    out = run(tmp_path, "steer", p, dirs)
    assert seen and set(seen) <= fold_rows(data, 1)
    assert not set(seen) & (fold_rows(data, 0) | fold_rows(data, 2))
    st = pd.read_csv(out / "steering.tsv", sep="\t")
    assert st.moved.max() == 1
    ds = SeqDataset(str(data), "train", mode="train", fold=0,
                    class_map=loss_weights.RegionClassMap.from_files(
                        class_bed(tmp_path, data), uniform_table(tmp_path)))
    counts = loss_weights.class_bin_counts_by_split(ds)["train"]
    cn = {c: n for c, n in zip(ds.class_map.class_names, counts)}
    tracks = {"rna": 6, "dnase": 1, "chip": 1}
    for _, u in st.groupby("update"):
        n = np.array([cn[c] * tracks[g] for c, g in zip(u["class"], u["group"])])
        assert np.isclose((u.weight * n).sum() / n.sum(), 1.0, rtol=1e-4)
        assert u.weight.min() >= 0.2 - 1e-5 and u.weight.max() <= 5.0 + 1e-5
    assert st.weight.std() > 0


def test_steered_run_resumes_exactly(tmp_path, monkeypatch):
    data = steer_data(tmp_path / "q1")
    dirs = [data, steer_data(tmp_path / "q2")]
    p = e022_params(tmp_path, data, steering=steer_cfg("qmap"))
    ref = run(tmp_path, "ref", p, dirs)
    monkeypatch.setenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", "3")
    with pytest.raises(Exception, match="stopped after save"):
        run(tmp_path, "resumed", p, dirs)
    monkeypatch.delenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES")
    out = run(tmp_path, "resumed", p, dirs)
    same_run(ref, out)
    a = pd.read_csv(ref / "steering.tsv", sep="\t")
    b = pd.read_csv(out / "steering.tsv", sep="\t").drop_duplicates(
        ["update", "class", "group"], keep="last")
    assert np.allclose(a.weight.to_numpy(), b.weight.to_numpy())


def test_steering_runs_with_compile(tmp_path):
    """compile: true (as E022): the steering pass must not call compiled modules, whose
    backward refuses retain_graph (the GPU smoke r6qltrhfbv7gcqwbgg98 failed so)."""
    data = steer_data(tmp_path / "q1")
    dirs = [data, steer_data(tmp_path / "q2")]
    p = e022_params(tmp_path, data, steering=steer_cfg("qmap"), epochs=1)
    p["train"]["compile"] = True
    out = run(tmp_path, "compiled", p, dirs)
    st = pd.read_csv(out / "steering.tsv", sep="\t")
    assert len(st) > 0 and st.moved.max() == 1
