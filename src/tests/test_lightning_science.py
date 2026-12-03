"""The pure functions in baskerville.lightning.science equal the Trainer path.

They are copies of Trainer methods (so later trainer.py changes can't silently change
the Lightning path); a failure here means the two have diverged.
"""

import filecmp

import numpy as np
import pytest
import torch

from baskerville.dataset import SeqDataset
from baskerville.lightning import science
from baskerville.loss_weights import RegionClassMap
from baskerville.seqnn import SeqNN
from baskerville.trainer import Trainer
from baskerville.types import ModelOutput
from tests import lightning_helpers as H


def make_trainer(tmp_path, data_dir, p, class_map=None, unit_map=None):
    out = tmp_path / "trainer_out"
    out.mkdir(exist_ok=True)
    train = [H.train_dataset(data_dir, class_map, unit_map)]
    valid = [SeqDataset(str(data_dir), "valid", mode="eval", fold=0)]
    torch.manual_seed(0)
    t = Trainer(p["train"], train, valid, str(out))
    return t, train


def weighted(tmp_path):
    data = H.make_data(tmp_path / "data")
    lw = H.group_weights(tmp_path, data)
    p = H.params(loss_weights=lw)
    cm = RegionClassMap.from_files(lw["bin_classes"], lw["class_weights"], "bg")
    return data, p, cm


def test_loss_weights_match(tmp_path):
    data, p, cm = weighted(tmp_path)
    t, train = make_trainer(tmp_path, data, p, class_map=cm)
    out = tmp_path / "ours"
    out.mkdir()
    lw = science.setup_loss_weights(
        train, p["train"]["loss_weights"], "poisson_mn", "cpu", out
    )
    for ours, theirs in [
        (lw.class_weights, t.class_weights),
        (lw.sample_weights, t.sample_weights),
        (lw.track_groups, t.track_groups),
    ]:
        assert len(ours) == len(theirs) == 1
        assert ours[0] is not None and torch.equal(ours[0], theirs[0])
    assert np.array_equal(lw.class_bin_counts[0], t.class_bin_counts[0])
    assert filecmp.cmp(
        out / "class_weights_ds0.tsv",
        tmp_path / "trainer_out/class_weights_ds0.tsv",
        shallow=False,
    )


def test_batch_weights_and_loss_match(tmp_path):
    data, p, cm = weighted(tmp_path)
    t, train = make_trainer(tmp_path, data, p, class_map=cm)
    lw = science.setup_loss_weights(
        train, p["train"]["loss_weights"], "poisson_mn", "cpu"
    )
    loss_fn = science.build_loss_fn(p["train"])
    t.train_sampler.set_epoch(0)
    for di_tensor, batch in t.train_dataload:
        theirs = t._batch_loss_weights(0, batch)
        ours = science.batch_loss_weights(lw, 0, batch, "cpu")
        for a, b in zip(ours, theirs):
            assert (a is None and b is None) or torch.equal(a, b)
        y = batch.coverage_targets.float()
        g = torch.Generator().manual_seed(int(batch.seq_index[0]))
        yh = ModelOutput(coverage=torch.rand(y.shape, generator=g) * 3 + 0.1)
        sw = torch.tensor(1.0)
        ref = t._compute_loss(yh, y, None, None, sw, 0, theirs[1], theirs[2])
        got = science.compute_loss(
            yh,
            y,
            None,
            None,
            sw,
            loss_fn=loss_fn,
            target_weights_cov=None,
            bin_weights=ours[1],
            sample_weights=ours[2],
        )
        assert torch.equal(got.loss, ref)


def test_deviation_loss_matches(tmp_path):
    data = H.rna_data(tmp_path / "data")
    dev = H.deviation_config(tmp_path, data)
    p = H.params(deviation_loss=dev)
    unit_map = RegionClassMap.unit_map(dev["bin_classes"], ["gene_var", "gene_const"])
    t, train = make_trainer(tmp_path, data, p, unit_map=unit_map)
    out = tmp_path / "ours"
    out.mkdir()
    module, lam = science.setup_deviation_loss(p["train"], train, "cpu", out)
    assert lam == t.dev_lambda == 0.5
    assert module.denominators == t.dev_module.denominators
    assert filecmp.cmp(
        out / "deviation_loss_setup.json",
        tmp_path / "trainer_out/deviation_loss_setup.json",
        shallow=False,
    )
    loss_fn = science.build_loss_fn(p["train"])
    t.train_sampler.set_epoch(0)
    t._dev_sums = [0.0, 0.0, 0]
    di_tensor, batch = next(iter(t.train_dataload))
    y = batch.coverage_targets.float()
    yh = ModelOutput(
        coverage=torch.rand(y.shape, generator=torch.Generator().manual_seed(0)) + 0.1
    )
    sw = torch.tensor(1.0)
    ref = t._compute_loss(yh, y, None, None, sw, 0, unit_mask=batch.unit_mask)
    got = science.compute_loss(
        yh,
        y,
        None,
        None,
        sw,
        loss_fn=loss_fn,
        target_weights_cov=None,
        dev_module=module,
        dev_lambda=lam,
        unit_mask=batch.unit_mask,
    )
    assert torch.equal(got.loss, ref)
    assert torch.equal(got.dev_loss, t._dev_sums[1])
    # off when lambda is 0
    assert science.setup_deviation_loss(H.params()["train"], train, "cpu") == (
        None,
        0.0,
    )


def test_target_weights_match(tmp_path):
    data = H.make_data(tmp_path / "data")
    rules = [{"assay": "rna", "weight": 0.5}, {"assay": "chip", "weight": 2.0}]
    p = H.params(loss_weight=rules)
    t, train = make_trainer(tmp_path, data, p)
    ours = science.target_weights(train, rules, "cpu")
    assert torch.equal(ours[0], t.target_weights[0])
    assert science.target_weights(train, [], "cpu") == [None]


@pytest.mark.parametrize(
    "opt", ["adam_constant", "adamw_free", "adamw_cosine", "sgd_constant"]
)
def test_optimizer_and_schedule_match(tmp_path, opt):
    data = H.make_data(tmp_path / "data")
    p = H.schedule_free(H.params())
    name, schedule = opt.split("_")
    p["train"].update({"optimizer": name, "schedule": schedule, "warmup_steps": 4})
    if schedule == "cosine":
        p["train"].update({"learning_rate_max": 0.01, "learning_rate_min": 0.001})
    t, _ = make_trainer(tmp_path, data, p)
    torch.manual_seed(0)
    model_a = SeqNN(p["model"]).model
    model_b = SeqNN(p["model"]).model
    model_b.load_state_dict(model_a.state_dict())
    t.model = model_a
    t._make_optimizer()
    t._make_scheduler()
    ours = science.make_optimizer(model_b, p["train"])
    sched = science.make_scheduler(ours, p["train"], len(t.train_dataload))
    assert type(ours) is type(t.optimizer)
    assert len(ours.param_groups) == len(t.optimizer.param_groups)
    names_b = {id(p_): n for n, p_ in model_b.named_parameters()}
    names_a = {id(p_): n for n, p_ in model_a.named_parameters()}
    for ga, gb in zip(t.optimizer.param_groups, ours.param_groups):
        assert [names_a[id(x)] for x in ga["params"]] == [
            names_b[id(x)] for x in gb["params"]
        ]
        # Trainer's free schedule adds a no-op LambdaLR, which writes initial_lr
        # (unused by schedule-free AdamW); science.make_scheduler returns None
        skip = {"params", "initial_lr"} if schedule == "free" else {"params"}
        assert {k: v for k, v in ga.items() if k not in skip} == {
            k: v for k, v in gb.items() if k not in skip
        }
    # lr over the schedule
    if schedule == "free":
        assert sched is None
        return
    for _ in range(12):
        lr_a = [g["lr"] for g in t.optimizer.param_groups]
        lr_b = [g["lr"] for g in ours.param_groups]
        assert lr_a == lr_b
        t.optimizer.step()
        ours.step()
        t.scheduler.step()
        sched.step()


def test_stop_stat_matches(tmp_path):
    data = H.make_data(tmp_path / "data")
    t, _ = make_trainer(tmp_path, data, H.params())
    results = [
        {"loss": 1.0, "r": 0.5, "r2": 0.2, "spec": 0.1},
        {"loss": 2.0, "r": None, "r2": None},
    ]
    for stop_stat, fallback in [({"r": 1, "r2": 0.25}, True), ({"spec": 2.0}, False)]:
        t.stop_stat, t.stop_stat_loss_fallback = stop_stat, fallback
        assert science.compute_stop_stat(
            results, stop_stat, fallback
        ) == t._compute_stop_stat(results)


def test_v1_scope_guards():
    base = H.params()["train"]
    for bad in [
        {"loss_weights": {"hook": {"name": "x"}}},
        {"loss_weights": {"meta_valid": {"bed": "x"}}},
        {"loss": "mlm"},
        {"mix_dtype": "float16"},
        {"seed": None},
    ]:
        with pytest.raises(ValueError):
            science.check_supported({**base, **bad})
    science.check_supported(base)
