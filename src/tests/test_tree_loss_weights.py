"""Output-loss bin / sample weights in PoissonTreeLoss (poisson_tree), and the
trainers running poisson_tree with weights, qmap and two datasets."""

import itertools
import json
import operator

import numpy as np
import pytest
import torch

from baskerville import loss_weights, metrics
from baskerville.metrics import (
    PoissonMultinomialLoss,
    PoissonTreeLoss,
    split_profile,
    tree_factors,
    weighted_reduce,
)
from baskerville.scripts import hound_train
from tests.test_output_loss_weights import (
    BINS,
    hot_weights,
    make_data,
    model_state,
    same,
    tiny_params,
)

# E022 lin09's loss knobs (weight_range / weight_exp as in its params.json)
E022 = dict(split_knee=32, split_step=0.09, weight_range=10, weight_exp=8)


class DaveTreeLoss(PoissonMultinomialLoss):
    """PoissonTreeLoss.forward verbatim from baskerville loss @ d2015d3 (= fb919dc)."""

    def __init__(
        self,
        total_weight=1,
        split_exp=0,
        split_knee=1,
        weight_range=1,
        weight_exp=4,
        epsilon=1e-9,
        reduction="mean",
        split_step=0,
    ):
        super().__init__(
            total_weight, weight_range, weight_exp, epsilon, reduction=reduction
        )
        self.split_exp = split_exp
        self.split_knee = split_knee
        self.split_step = split_step

    def forward(self, y_pred, y_true, target_weights=None):
        seq_len = y_true.shape[-1]
        factors = tree_factors(seq_len)
        self._setup_position_weights(seq_len, y_true.device)
        y_true = y_true * self.position_weights
        y_pred = y_pred * self.position_weights

        sizes = list(itertools.accumulate(factors, operator.mul))
        c = split_profile(sizes, self.split_exp, self.split_knee, self.split_step)
        t = self.total_weight
        if self.split_step:
            t = split_profile([2 * sizes[-1]], 0, self.split_knee, self.split_step)[0]
        coefs = [c[0]] + [b - a for a, b in zip(c, c[1:])] + [t - c[-1]]
        loss = 0
        for level, coef in enumerate(coefs):
            if coef != 0:
                loss = loss + coef * self._poisson(y_true, y_pred).sum(dim=-1)
            if level < len(factors):
                y_true = y_true.unflatten(-1, (-1, factors[level])).sum(dim=-1)
                y_pred = y_pred.unflatten(-1, (-1, factors[level])).sum(dim=-1)
        return weighted_reduce(loss / self.weights_sum, target_weights, self.reduction)


def data(B=3, T=4, L=96, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(B, T, L, generator=g, dtype=dtype) * 5) * (
        torch.rand(B, T, L, generator=g) < 0.8
    )
    yp = torch.rand(B, T, L, generator=g, dtype=dtype) * 5 + 0.1
    bw = torch.rand(B, L, generator=g, dtype=dtype) * 3 + 0.2
    bw3 = torch.rand(B, T, L, generator=g, dtype=dtype) * 3 + 0.2
    sw = torch.rand(B, generator=g, dtype=dtype) + 0.5
    return yp, y, bw, bw3, sw


def loss_and_grad(fn, yp, y, **kw):
    yp = yp.detach().clone().requires_grad_()
    loss = fn(yp, y, **kw)
    (grad,) = torch.autograd.grad(loss, yp)
    return loss.detach(), grad


KNOBS = [
    dict(total_weight=0.3, split_exp=0.5, split_knee=2, weight_range=10, weight_exp=8),
    dict(split_knee=4, split_step=0.2, weight_range=10, weight_exp=8),
    E022,
]


# -- 1. no weights: identical to Dave's PoissonTreeLoss ---------------------------


@pytest.mark.parametrize("knobs", KNOBS)
@pytest.mark.parametrize("L", [96, 128, 24576])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unweighted_identical_to_d2015d3(knobs, L, dtype):
    yp, y, *_ = data(B=2, T=3, L=L, dtype=dtype)
    tw = torch.rand(1, 3, dtype=dtype) + 0.5
    for target_weights in (None, tw):
        ref = loss_and_grad(DaveTreeLoss(**knobs), yp, y, target_weights=target_weights)
        for kw in ({}, {"bin_weights": None, "sample_weights": None}):
            out = loss_and_grad(
                PoissonTreeLoss(**knobs), yp, y, target_weights=target_weights, **kw
            )
            assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])


def test_unweighted_identical_to_d2015d3_bf16_autocast():
    yp, y, *_ = data(B=2, T=3, L=24576)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = loss_and_grad(DaveTreeLoss(**E022), yp.bfloat16(), y)
        out = loss_and_grad(PoissonTreeLoss(**E022), yp.bfloat16(), y)
    assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])


def test_all_ones_weights_equal_unweighted():
    yp, y, bw, bw3, sw = data()
    fn = PoissonTreeLoss(**E022)
    ref = loss_and_grad(fn, yp, y)
    for kw in (
        {"bin_weights": torch.ones_like(bw)},
        {"bin_weights": torch.ones_like(bw3)},
        {"sample_weights": torch.ones_like(sw)},
    ):
        out = loss_and_grad(fn, yp, y, **kw)
        torch.testing.assert_close(out[0], ref[0], rtol=0, atol=0)
        torch.testing.assert_close(out[1], ref[1], rtol=0, atol=0)


# -- 2. flat split weights: weighted tree == weighted poisson_mn up to a constant --


@pytest.mark.parametrize("L", [64, 96])
@pytest.mark.parametrize("bins", ["shared", "per_track"])
def test_flat_weighted_tree_matches_weighted_poisson_mn(L, bins):
    yp, y, bw, bw3, sw = data(L=L, dtype=torch.float64)
    yp2 = data(L=L, seed=7, dtype=torch.float64)[0]
    kw = dict(bin_weights=bw if bins == "shared" else bw3, sample_weights=sw)
    tw = torch.rand(1, 4, dtype=torch.float64) + 0.5
    pmn = PoissonMultinomialLoss(0.25, 10, 8, epsilon=0)
    tree = PoissonTreeLoss(0.25, split_exp=0, weight_range=10, weight_exp=8, epsilon=0)
    diffs = []
    for p in (yp, yp2):
        lp, gp = loss_and_grad(pmn, p, y, target_weights=tw, **kw)
        lt, gt = loss_and_grad(tree, p, y, target_weights=tw, **kw)
        torch.testing.assert_close(gt, gp, rtol=1e-10, atol=1e-13)
        diffs.append(lt - lp)
    # the constant doesn't depend on the predictions (it is 0 with epsilon 0)
    torch.testing.assert_close(diffs[0], diffs[1], rtol=0, atol=1e-12)


def test_flat_weighted_tree_matches_poisson_mn_default_epsilon():
    """With the default epsilon (as trained) the gradients still agree closely."""
    yp, y, bw, _, sw = data(L=64)
    kw = dict(bin_weights=bw, sample_weights=sw)
    gp = loss_and_grad(PoissonMultinomialLoss(0.25, 10, 8), yp, y, **kw)[1]
    gt = loss_and_grad(
        PoissonTreeLoss(0.25, weight_range=10, weight_exp=8), yp, y, **kw
    )[1]
    torch.testing.assert_close(gt, gp, rtol=1e-5, atol=1e-8)


# -- 3. with weights, lambda = y is the minimum -------------------------------------


@pytest.mark.parametrize(
    "knobs",
    [
        dict(total_weight=0.3, split_exp=0.5, split_knee=2),
        dict(split_knee=4, split_step=0.2),
        dict(split_knee=32, split_step=0.09),
    ],
    ids=["power_law", "split_step", "e022"],
)
@pytest.mark.parametrize("bins", ["shared", "per_track"])
def test_weighted_minimum_at_targets(knobs, bins):
    L = 24576 if knobs.get("split_knee") == 32 else 96
    _, _, bw, bw3, sw = data(B=2, T=3, L=L, dtype=torch.float64)
    g = torch.Generator().manual_seed(3)
    y = torch.rand(2, 3, L, generator=g, dtype=torch.float64) * 5 + 0.05
    kw = dict(bin_weights=bw if bins == "shared" else bw3, sample_weights=sw)
    fn = PoissonTreeLoss(weight_range=10, weight_exp=8, epsilon=0, **knobs)
    loss0, grad0 = loss_and_grad(fn, y, y, **kw)
    assert grad0.abs().max() < 1e-12 * max(1.0, float(loss0.abs()))
    for seed in range(5):
        eps = torch.randn(y.shape, generator=g, dtype=torch.float64) * 0.05
        pert = (y * (1 + eps)).clamp_min(1e-3)
        assert float(fn(pert, y, **kw)) > float(loss0)


# -- 4. window lengths 2^k * m ----------------------------------------------------


def weighted_reference(yp, y, w, wsum, c, t, factors):
    """t * P(total) + sum_k c_k * multinomial split NLL, on weighted y and lambda."""
    a, b = yp * w, y * w
    loss = 0
    for ck, f in zip(c, factors):
        a, b = a.unflatten(-1, (-1, f)), b.unflatten(-1, (-1, f))
        ap = a.sum(-1, keepdim=True)
        loss = loss + ck * (-b * torch.log(a / ap)).sum((-2, -1))
        a, b = ap.squeeze(-1), b.sum(-1)
    total = (a - b * torch.log(a)).sum(-1)
    return (loss + t * total) / wsum


@pytest.mark.parametrize("L", [8, 24, 48, 96, 160, 16384, 24576])
@pytest.mark.parametrize("step", [0, 0.09])
def test_lengths_2k_m_match_weighted_reference(L, step):
    yp, y, _, bw3, sw = data(B=2, T=2, L=L, dtype=torch.float64)
    knee = 2 if L < 1000 else 32
    fn = PoissonTreeLoss(
        0.3,
        split_exp=0.5,
        split_knee=knee,
        weight_range=10,
        weight_exp=8,
        epsilon=0,
        split_step=step,
    )
    loss, grad = loss_and_grad(fn, yp, y, bin_weights=bw3, sample_weights=sw)
    factors = tree_factors(L)
    assert int(np.prod(factors)) == L
    sizes = list(itertools.accumulate(factors, operator.mul))
    c = split_profile(sizes, 0.5, knee, step)
    t = split_profile([2 * sizes[-1]], 0, knee, step)[0] if step else 0.3
    # the loss forms position x bin weights in float32, as poisson_mn does
    w = (metrics.position_weights(L, 10, 8) * bw3.float()).double()
    ypr = yp.detach().clone().requires_grad_()
    ref = weighted_reference(ypr, y, w, fn.weights_sum.double(), c, t, factors)
    ref = (ref * sw.unsqueeze(1)).mean()
    (gref,) = torch.autograd.grad(ref, ypr)
    torch.testing.assert_close(loss, ref.detach(), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(grad, gref, rtol=1e-9, atol=1e-13)


def test_24576_is_13_halvings_then_3():
    assert tree_factors(24576) == [2] * 13 + [3]


# -- 5. RC flip -------------------------------------------------------------------


@pytest.mark.parametrize("L", [96, 24576])
def test_rc_flipped_weights_match_flipped_targets(L):
    """The tree's blocks and the position weights are symmetric under reversal, so
    flipping targets, predictions and bin weights together leaves the loss and the
    (flipped) gradient unchanged; flipping the targets without the weights does not."""
    yp, y, bw, bw3, sw = data(B=2, T=3, L=L, dtype=torch.float64)
    fn = PoissonTreeLoss(**E022)
    for w in (bw, bw3):
        loss, grad = loss_and_grad(fn, yp, y, bin_weights=w, sample_weights=sw)
        fl, fg = loss_and_grad(
            fn, yp.flip(-1), y.flip(-1), bin_weights=w.flip(-1), sample_weights=sw
        )
        torch.testing.assert_close(fl, loss, rtol=1e-12, atol=0)
        torch.testing.assert_close(fg.flip(-1), grad, rtol=1e-10, atol=1e-14)
        stale = fn(yp.flip(-1), y.flip(-1), bin_weights=w, sample_weights=sw)
        assert not torch.isclose(stale, loss, rtol=1e-6)


def test_trainer_bin_weights_follow_rc_labels(tmp_path):
    """hound_train's dataset path: an RC item's bin_labels are flipped with its targets,
    and the trainer's (B x T x L) weights computed from them are flipped too."""
    from baskerville.dataset import SeqDataset

    d = make_data(tmp_path / "d")
    lw = hot_weights(tmp_path, d, 4.0)
    cm = loss_weights.RegionClassMap.from_files(
        lw["bin_classes"], lw["class_weights"], lw["default_class"]
    )
    ds = SeqDataset(str(d), "train", mode="train", fold=0, class_map=cm)
    for i in range(len(ds)):
        fwd, rev = ds[(i, 0, False)], ds[(i, 0, True)]
        assert torch.equal(rev.bin_labels, fwd.bin_labels.flip(0))
        assert torch.equal(
            rev.coverage_targets, fwd.coverage_targets[ds.strand_pair].flip(-1)
        )


# -- 6. trainers --------------------------------------------------------------------


def tree_params(epochs=1, **train):
    p = tiny_params(epochs)
    p["train"].update(
        {"loss": "poisson_tree", "split_knee": 2, "split_step": 0.09, "seed": 1}
    )
    del p["train"]["total_weight"]  # split_step sets t
    p["train"].update(train)
    return p


def run(tmp_path, name, p, *dirs):
    pf = tmp_path / f"{name}.json"
    pf.write_text(json.dumps(p))
    out = tmp_path / name
    hound_train.main(["-o", str(out), "--fold", "0", str(pf), *map(str, dirs)])
    return out


def test_hound_train_poisson_tree_weights(tmp_path):
    d = make_data(tmp_path / "d")
    a = model_state(run(tmp_path, "u", tree_params(2), d))
    lw = hot_weights(tmp_path, d, 4.0)
    b = model_state(run(tmp_path, "w", tree_params(2, loss_weights=lw), d))
    assert not same(a, b)
    ones = hot_weights(tmp_path, d, 1.0)
    c = model_state(run(tmp_path, "o", tree_params(2, loss_weights=ones), d))
    # all-ones class weights take the weighted code path; equal up to float rounding
    for k in a:
        torch.testing.assert_close(a[k], c[k], rtol=2e-3, atol=2e-5)


def two_heads(p):
    head = p["model"].pop("head_human")
    p["model"]["head_human"] = head
    p["model"]["head_mouse"] = dict(head)
    return p


def ckpt(out):
    return torch.load(out / "checkpoint.pth", map_location="cpu", weights_only=False)


def test_hound_train_two_datasets_weights_on_one(tmp_path):
    """hg38 + mm10 style: class weights on dataset 0 only; dataset 1 trains unweighted."""
    d0, d1 = make_data(tmp_path / "d0"), make_data(tmp_path / "d1")
    lw = hot_weights(tmp_path, d0, 4.0)
    p = two_heads(tree_params(1, loss_weights=dict(lw, dataset=0)))
    out = run(tmp_path, "two", p, d0, d1)
    assert (out / "class_weights_ds0.tsv").exists()
    assert not (out / "class_weights_ds1.tsv").exists()
    state = ckpt(out)
    assert state["class_weights"][0] is not None and state["class_weights"][1] is None


def test_two_datasets_need_explicit_dataset_index(tmp_path):
    d0, d1 = make_data(tmp_path / "d0"), make_data(tmp_path / "d1")
    p = two_heads(tree_params(1, loss_weights=hot_weights(tmp_path, d0, 4.0)))
    with pytest.raises(SystemExit):
        run(tmp_path, "x", p, d0, d1)
    p["train"]["loss_weights"]["dataset"] = 2
    with pytest.raises(SystemExit):
        run(tmp_path, "y", p, d0, d1)


def test_weighted_dataset():
    wd = loss_weights.weighted_dataset
    assert wd({}, 2) is None and wd(None, 1) is None
    assert wd({"bin_classes": "x"}, 1) == 0
    assert wd({"sample_weights": "x", "dataset": 1}, 2) == 1
    for di in (None, -1, 2, True, "0"):
        cfg = (
            {"bin_classes": "x"} if di is None else {"bin_classes": "x", "dataset": di}
        )
        with pytest.raises(ValueError):
            wd(cfg, 2)


def test_trainer_sample_weights_only_on_weighted_dataset(tmp_path):
    """sample_weights keyed to dataset 0's windows aren't applied to dataset 1."""
    import pandas as pd

    d0, d1 = make_data(tmp_path / "d0"), make_data(tmp_path / "d1")
    bed = pd.read_csv(d0 / "sequences.bed", sep="\t", header=None)
    sw = tmp_path / "sw.tsv"
    weights = 2.0 + np.arange(len(bed))
    pd.DataFrame(
        {"chrom": bed[0], "start": bed[1], "end": bed[2], "weight": weights}
    ).to_csv(sw, sep="\t", index=False)
    lw = {"sample_weights": str(sw), "dataset": 0}
    out = run(tmp_path, "sw", two_heads(tree_params(1, loss_weights=lw)), d0, d1)
    state = ckpt(out)
    assert state["sample_weights"][0] is not None
    assert state["sample_weights"][1] is None


def test_qmap_term_active_on_toy_data(tmp_path):
    """The toy qmap data has a group, so the parity / DDP variants exercise qmap."""
    from baskerville.dataset import SeqDataset
    from baskerville.lightning import science
    from tests import lightning_helpers as H

    d = H.qmap_data(tmp_path / "q")
    ds = SeqDataset(str(d), "train", mode="train", fold=0)
    p = H.e022_tree(H.params(), tmp_path, d)["train"]
    weights, fns = science.build_qmap_fns(p, [ds, ds], "cpu")
    assert weights == [0.057, 0.02772] and len(fns) == 2
    g = torch.Generator().manual_seed(0)
    y = torch.rand(2, 4, BINS, generator=g) * 3
    yp = torch.rand(2, 4, BINS, generator=g) * 3
    assert float(fns[0](yp, y)) > 1e-3 and float(fns[0](y, y)) < 1e-6
    # build_loss_fn: E022's knobs reach PoissonTreeLoss; split_step refuses total_weight
    fn = science.build_loss_fn(p)
    assert isinstance(fn, PoissonTreeLoss)
    assert (fn.split_step, fn.split_knee) == (0.09, 2)
    with pytest.raises(ValueError):
        science.build_loss_fn(dict(p, total_weight=0.2))
