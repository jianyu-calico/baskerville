"""Online per-window weights by alignment with a cached steering direction
(online_weights.WindowAlignmentHook)."""

import numpy as np
import pandas as pd
import pytest
import torch

from baskerville.online_weights import WindowAlignmentHook
from tests.test_online_weights import ONES, hook_spec, params_for, run
from tests.test_output_loss_weights import make_data, model_state, same

CLS = "baskerville.online_weights:WindowAlignmentHook"


@pytest.fixture
def data_dir(tmp_path):
    return make_data(tmp_path / "data")


def train_mean(out, ckpt="checkpoint.pth"):
    """Weights of the training windows (fold2 for --fold 0) from a checkpoint."""
    state = torch.load(out / ckpt, map_location="cpu")
    return state["sample_weights"][0]


def test_eta_zero_is_bit_identical_to_no_hook(tmp_path, data_dir):
    static = run(tmp_path, data_dir, "static", params_for(tmp_path, data_dir, table=ONES, dropout=0.3))
    hook = hook_spec(CLS, eta=0.0, refresh_every=1, direction_batches=1)
    online = run(tmp_path, data_dir, "eta0", params_for(tmp_path, data_dir, table=ONES, hook=hook, dropout=0.3))
    assert same(model_state(static), model_state(online))
    log = pd.read_csv(online / "window_weights.tsv", sep="\t")
    assert log.step.tolist() == [0, 1, 2, 3]  # 2 steps x 2 epochs
    assert (log.w_min == 1).all() and (log.w_max == 1).all()
    steer = pd.read_csv(online / "window_steer.tsv", sep="\t")
    assert steer.step.tolist() == [0, 1, 2, 3] and (steer.L_coverage > 0).all()


class CompareWindowAlignment:
    """At step 1: the hook's FD per-window alignment vs the exact one,
    d/dw_i [grad_theta L(theta, w) . direction], same dropout masks and precision."""

    result = None
    dtype = "float32"

    def before_step(self, trainer, batch, di):
        if trainer._step != 1:
            return
        hook = WindowAlignmentHook(fd_dtype=CompareWindowAlignment.dtype, direction_batches=2, eps=1e-3, eps_rel=None)
        hook.refresh(trainer, 1)
        direction = hook.direction
        a_fd, idx = hook.alignment(trainer, batch, direction, 1)
        dtype = hook.resolved_fd_dtype(trainer)
        w = hook._weights(trainer).detach().clone().requires_grad_(True)
        params = trainer.trainable_params()
        y = trainer.forward(batch, rng_seed=hook.fd_seed(1), grad=True, dtype=dtype)
        loss = trainer.loss_from_pred(y, batch, dtype=dtype, sample_weights=w)
        g = torch.autograd.grad(loss, params, create_graph=True)
        s = sum((gi * d).sum() for gi, d in zip(g, direction))
        (a_exact,) = torch.autograd.grad(s, w)
        CompareWindowAlignment.result = (a_fd, a_exact.detach()[idx], idx)


@pytest.mark.parametrize("dtype, dropout", [("float32", 0.0), ("float32", 0.3), ("auto", 0.3)])
def test_finite_difference_matches_exact_per_window(tmp_path, data_dir, dtype, dropout):
    CompareWindowAlignment.result = None
    CompareWindowAlignment.dtype = dtype
    hook = hook_spec(f"{__name__}:CompareWindowAlignment")
    run(tmp_path, data_dir, f"fd_{dtype}_{dropout}", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=1, dropout=dropout))
    fd, exact, idx = CompareWindowAlignment.result
    assert len(idx) == 2
    # fp32 FD: truncation (~1% at eps 1e-3) and roundoff (~1% at 1e-4) bound the agreement
    assert torch.allclose(fd.double(), exact.double(), rtol=2e-2, atol=1e-3 * float(exact.abs().max()))
    assert torch.equal(torch.sign(fd), torch.sign(exact))


class FixedAlignment(WindowAlignmentHook):
    """Alignment +1 for the first batch window, -1 for the second."""

    def alignment(self, trainer, batch, direction, step, eps=None, dtype=None, return_fd=False):
        idx = torch.unique(trainer.to_device(batch).seq_index.long())
        a = torch.tensor([1.0, -1.0][: len(idx)], device=idx.device)
        return (a, idx, 0.0) if return_fd else (a, idx)


def test_update_follows_alignment_and_projection_holds(tmp_path, data_dir):
    hook = hook_spec(f"{__name__}:FixedAlignment", eta=0.5, refresh_every=100, direction_batches=1, lo=0.5, hi=2.0, check=False)
    out = run(tmp_path, data_dir, "fixed", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=1))
    log = pd.read_csv(out / "window_weights.tsv", sep="\t")
    first = [float(x) for x in str(log.w_batch[0]).split(",")]
    assert first[0] > 1 > first[1]
    snap = pd.read_csv(out / "window_weights_e0.tsv.gz", sep="\t")
    assert len(snap) == 4 and abs(snap.weight.mean() - 1) < 1e-6
    assert (snap.weight >= 0.5 - 1e-6).all() and (snap.weight <= 2.0 + 1e-6).all()
    w = train_mean(out)
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    other = np.flatnonzero(bed[3].to_numpy() != "fold2")
    assert torch.all(w[other] == 1)  # only training windows move


def test_direction_refreshes_at_epoch_starts_and_every_k(tmp_path, data_dir):
    hook = hook_spec(CLS, eta=0.1, refresh_every=100, direction_batches=1)
    out = run(tmp_path, data_dir, "k100", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=3))
    steer = pd.read_csv(out / "window_steer.tsv", sep="\t")
    assert steer.step.tolist() == [0, 2, 4]  # each epoch start (2 steps per epoch)
    hook = hook_spec(CLS, eta=0.1, refresh_every=1, direction_batches=1)
    out = run(tmp_path, data_dir, "k1", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=1))
    assert pd.read_csv(out / "window_steer.tsv", sep="\t").step.tolist() == [0, 1]
    log = pd.read_csv(out / "window_weights.tsv", sep="\t")
    assert np.isfinite(log.fd_check_ratio[log.refreshed == 1]).all()


def test_resume_is_identical_and_logs_are_truncated(tmp_path, data_dir):
    hook = hook_spec(CLS, eta=0.5, refresh_every=100, direction_batches=1)
    full = run(tmp_path, data_dir, "full", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=3))
    run(tmp_path, data_dir, "resumed", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=1))
    # a stray row "after the checkpoint", as a preempted epoch would leave
    with open(tmp_path / "resumed" / "window_weights.tsv", "a") as f:
        f.write("\t".join(["99"] + ["0"] * 14) + "\n")
    resumed = run(tmp_path, data_dir, "resumed", params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=3))
    a = torch.load(full / "checkpoint.pth", map_location="cpu")
    b = torch.load(resumed / "checkpoint.pth", map_location="cpu")
    assert same(a["model"], b["model"])
    assert torch.equal(a["sample_weights"][0], b["sample_weights"][0])
    assert not torch.all(a["sample_weights"][0] == 1)
    assert a["hook_state"] == b["hook_state"] and a["hook_state"]["updates"] == 6
    la = pd.read_csv(full / "window_weights.tsv", sep="\t")
    lb = pd.read_csv(resumed / "window_weights.tsv", sep="\t")
    assert lb.step.tolist() == la.step.tolist() == [0, 1, 2, 3, 4, 5]


def test_with_train_window_subset(tmp_path, data_dir):
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    train = bed[bed[3] == "fold2"]
    keep = tmp_path / "keep.bed"
    train.iloc[[0, 1]][[0, 1, 2]].to_csv(keep, sep="\t", header=False, index=False)
    hook = hook_spec(f"{__name__}:FixedAlignment", eta=0.5, refresh_every=100, direction_batches=1, check=False)
    p = params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=1)
    p["train"]["train_windows"] = {"bed": str(keep)}
    out = run(tmp_path, data_dir, "subset", p)
    snap = pd.read_csv(out / "window_weights_e0.tsv.gz", sep="\t")
    assert len(snap) == 2 and abs(snap.weight.mean() - 1) < 1e-6
    w = train_mean(out)
    dropped = train.index[[2, 3]].to_numpy()
    assert torch.all(w[dropped] == 1)


def test_bad_arguments():
    for kw in ({"steer": {"eqtl": 1.0}}, {"steer": {}}, {"refresh_every": 0}, {"lo": 1.5}, {"fd_dtype": "x"},
               {"lo": 0.0}, {"ema": 1.0}, {"ema": -0.1}, {"eps_rel": 0}, {"eps_rel": None}, {"eps_rel": None, "eps": 0}):
        with pytest.raises(ValueError):
            WindowAlignmentHook(**kw)


def test_hook_without_class_weights(tmp_path, data_dir):
    """meta_valid + the window hook with no region-class table (sample weights only)."""
    hook = hook_spec(CLS, eta=0.5, refresh_every=100, direction_batches=1)
    p = params_for(tmp_path, data_dir, table=ONES, hook=hook, epochs=1)
    for k in ("bin_classes", "class_weights", "default_class"):
        p["train"]["loss_weights"].pop(k)
    out = run(tmp_path, data_dir, "noclass", p)
    snap = pd.read_csv(out / "window_weights_e0.tsv.gz", sep="\t")
    assert len(snap) == 4 and abs(snap.weight.mean() - 1) < 1e-6 and snap.weight.std() > 0
    assert torch.load(out / "checkpoint.pth", map_location="cpu")["class_weights"][0] is None


# -- follow-ups from the independent check of 71f72dc (2026-11-29) -----------------


class CheckDirection:
    """At step 1: the refreshed direction on one meta batch vs +grad of the meta loss on that
    batch and dropout seed (the sign that makes a_i > 0 mean "helps the steering loss")."""

    cos = None

    def before_step(self, trainer, batch, di):
        if trainer._step != 1:
            return
        hook = WindowAlignmentHook(direction_batches=1)
        meta = trainer.next_meta_batch()
        trainer.next_meta_batch = lambda: meta
        hook.refresh(trainer, 1)
        params = trainer.trainable_params()
        for p in params:
            p.grad = None
        with trainer.frozen_norm_stats():
            y = trainer.forward(meta, rng_seed=hook.val_seed(1, 0), grad=True)
            trainer.val_objective(y, meta).backward()
        g = [p.grad.detach().float() for p in params]
        gn = torch.sqrt(sum((x * x).sum() for x in g))
        CheckDirection.cos = float(sum((x * d).sum() for x, d in zip(g, hook.direction)) / gn)
        for p in params:
            p.grad = None
        del trainer.next_meta_batch


def test_direction_is_plus_the_steering_gradient(tmp_path, data_dir):
    CheckDirection.cos = None
    run(tmp_path, data_dir, "dir", params_for(tmp_path, data_dir, table=ONES, epochs=1, dropout=0.3,
                                              hook=hook_spec(f"{__name__}:CheckDirection")))
    assert CheckDirection.cos > 0.9999


class GrowingAlignment(WindowAlignmentHook):
    """rms(a) = 1, 2, 3, ... at successive updates."""

    def alignment(self, trainer, batch, direction, step, eps=None, dtype=None, return_fd=False):
        idx = torch.unique(trainer.to_device(batch).seq_index.long())
        k = float(self.updates + 1)
        a = torch.tensor([k, -k][: len(idx)], device=idx.device)
        return (a, idx, 0.0) if return_fd else (a, idx)


def test_scale_is_the_ema_of_rms(tmp_path, data_dir):
    hook = hook_spec(f"{__name__}:GrowingAlignment", eta=0.1, ema=0.9, refresh_every=100, direction_batches=1,
                     check=False)
    out = run(tmp_path, data_dir, "ema", params_for(tmp_path, data_dir, table=ONES, hook=hook))
    log = pd.read_csv(out / "window_weights.tsv", sep="\t")
    expect, s = [], None
    for k in (1, 2, 3, 4):
        s = k if s is None else 0.9 * s + 0.1 * k
        expect.append(s)
    assert np.allclose(log.a_scale, expect)


def test_check_flags_an_unresolved_finite_difference(tmp_path, data_dir):
    good = run(tmp_path, data_dir, "good", params_for(tmp_path, data_dir, table=ONES, epochs=1,
                                                      hook=hook_spec(CLS, eta=0.1, direction_batches=1)))
    log = pd.read_csv(good / "window_weights.tsv", sep="\t")
    r, e = log.fd_check_ratio.dropna(), log.fd_check_err.dropna()
    assert len(r) and (abs(r - 1) < 0.05).all() and (e < 0.01).all()
    # bf16 forwards at a tiny step: the difference is lost in rounding
    bad = hook_spec(CLS, eta=0.1, direction_batches=1, fd_dtype="bfloat16", eps=1e-7, eps_rel=None, check_action="abort")
    with pytest.raises(RuntimeError, match="isn't resolved"):
        run(tmp_path, data_dir, "bad", params_for(tmp_path, data_dir, table=ONES, epochs=1, hook=bad))


def test_resume_with_dropout_is_identical(tmp_path, data_dir):
    hook = hook_spec(CLS, eta=0.5, refresh_every=100, direction_batches=1)
    full = run(tmp_path, data_dir, "full", params_for(tmp_path, data_dir, table=ONES, epochs=3, dropout=0.3, hook=hook))
    run(tmp_path, data_dir, "res", params_for(tmp_path, data_dir, table=ONES, epochs=1, dropout=0.3, hook=hook))
    res = run(tmp_path, data_dir, "res", params_for(tmp_path, data_dir, table=ONES, epochs=3, dropout=0.3, hook=hook))
    a = torch.load(full / "checkpoint.pth", map_location="cpu")
    b = torch.load(res / "checkpoint.pth", map_location="cpu")
    assert same(a["model"], b["model"]) and torch.equal(a["sample_weights"][0], b["sample_weights"][0])


class NoDirection(WindowAlignmentHook):
    def part_gradient(self, trainer, part, step):
        return None, 0.0, 0.0, []


def test_missing_direction_retries_on_the_refresh_schedule(tmp_path, data_dir):
    hook = hook_spec(f"{__name__}:NoDirection", refresh_every=100, direction_batches=1)
    with pytest.warns(UserWarning, match="no direction"):
        out = run(tmp_path, data_dir, "nodir", params_for(tmp_path, data_dir, table=ONES, hook=hook))
    assert pd.read_csv(out / "window_steer.tsv", sep="\t").step.tolist() == [0, 2]  # epoch starts only
    log = pd.read_csv(out / "window_weights.tsv", sep="\t")
    assert (log.skipped == 1).all()
    assert torch.load(out / "checkpoint.pth", map_location="cpu")["hook_state"]["updates"] == 0


def test_static_weights_outside_bounds_warn(tmp_path, data_dir):
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    sw = bed[[0, 1, 2]].copy()
    sw.columns = ["chrom", "start", "end"]
    sw["weight"] = [1.0] * (len(sw) - 1) + [40.0]
    f = tmp_path / "sw.tsv"
    sw.to_csv(f, sep="\t", index=False)
    p = params_for(tmp_path, data_dir, table=ONES, epochs=1, hook=hook_spec(CLS, eta=0.1, direction_batches=1))
    p["train"]["loss_weights"]["sample_weights"] = str(f)
    with pytest.warns(UserWarning, match="outside"):
        run(tmp_path, data_dir, "static", p)


def test_non_poisson_mn_loss_gets_a_clear_message():
    class T:
        loss = "mse"

    with pytest.raises(ValueError, match="poisson_mn"):
        WindowAlignmentHook()._weights(T())


class OrthogonalCheck(WindowAlignmentHook):
    """At step 1: a direction orthogonal to the training gradient; its tiny exact value
    must not trip the check (the error is judged against |grad L_train|)."""

    result = None

    def before_step(self, trainer, batch, di):
        if trainer._step != 1:
            OrthogonalCheck.result = OrthogonalCheck.result
            return
        params = trainer.trainable_params()
        for p in params:
            p.grad = None
        with trainer.frozen_norm_stats():
            y = trainer.forward(batch, rng_seed=self.fd_seed(1), grad=True, dtype=torch.float32)
            trainer.loss_from_pred(y, batch, dtype=torch.float32).backward()
        g = [p.grad.detach().float().clone() for p in params]
        for p in params:
            p.grad = None
        r = [torch.randn_like(x) for x in g]
        dot = sum((a * b).sum() for a, b in zip(r, g)) / sum((x * x).sum() for x in g)
        d = [a - dot * b for a, b in zip(r, g)]  # orthogonal to g
        n = torch.sqrt(sum((x * x).sum() for x in d))
        d = [x / n for x in d]
        _, _, fd = self.alignment(trainer, batch, d, 1, return_fd=True)
        OrthogonalCheck.result = self.check_ratio(trainer, batch, d, 1, self.step_size(trainer), fd)


def test_check_does_not_flag_an_orthogonal_direction(tmp_path, data_dir):
    OrthogonalCheck.result = None
    hook = hook_spec(f"{__name__}:OrthogonalCheck", check_action="abort", direction_batches=1)
    run(tmp_path, data_dir, "orth", params_for(tmp_path, data_dir, table=ONES, epochs=1, hook=hook))
    ratio, err = OrthogonalCheck.result
    assert err < 0.05  # resolved, though the ratio of two near-zero numbers is meaningless
