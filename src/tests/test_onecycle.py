"""Opt-in OneCycleLR and LR-range-test schedules of hound_train_pl
(science.make_scheduler, schedule "onecycle" / "lr_range"). CPU only."""

import math

import pytest
import torch
from torch.optim.lr_scheduler import OneCycleLR

from baskerville.lightning import science


def model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))


RULES = [
    {"regex": "bias", "weight_decay": 0.0},
    {"regex": r"^1\.weight", "weight_decay": 0.01, "lr_mult": 0.1},
]


def onecycle_params(**kw):
    p = {
        "optimizer": "adamw",
        "schedule": "onecycle",
        "learning_rate": 0.01,
        "beta1": 0.9,
        "beta2": 0.995,
        "weight_decay": 0.01,
        "weight_decay_rules": RULES,
        "train_epochs_max": 4,
    }
    p.update(kw)
    return p


def run(p, steps_per_epoch, n=None):
    m = model()
    opt = science.make_optimizer(m, p)
    sched = science.make_scheduler(opt, p, steps_per_epoch)
    lrs, beta1s = [], []
    n = p["train_epochs_max"] * steps_per_epoch if n is None else n
    for _ in range(n):
        lrs.append([g["lr"] for g in opt.param_groups])
        beta1s.append([g["betas"][0] for g in opt.param_groups])
        m(torch.randn(2, 3)).sum().backward()
        opt.step()
        opt.zero_grad()
        sched.step()
    return opt, sched, lrs, beta1s


def test_onecycle_uses_torch_adamw_not_schedule_free():
    opt = science.make_optimizer(model(), onecycle_params())
    assert type(opt) is torch.optim.AdamW


def test_onecycle_matches_torch_per_group_and_keeps_lr_mult():
    p = onecycle_params(onecycle_pct_start=0.25)
    opt, _, lrs, beta1s = run(p, steps_per_epoch=10)
    # a reference OneCycleLR on one group with max_lr = learning_rate
    ref_opt = torch.optim.AdamW(torch.nn.Linear(1, 1).parameters(), lr=0.01)
    ref = OneCycleLR(ref_opt, max_lr=0.01, total_steps=40, pct_start=0.25)
    ref_lrs, ref_b1 = [], []
    for _ in range(40):
        ref_lrs.append(ref_opt.param_groups[0]["lr"])
        ref_b1.append(ref_opt.param_groups[0]["betas"][0])
        ref_opt.step()
        ref.step()
    mults = [g["lr_mult"] or 1 for g in opt.param_groups]
    assert 0.1 in mults and 1 in mults
    for step in range(40):
        for gi, mult in enumerate(mults):
            assert lrs[step][gi] == pytest.approx(ref_lrs[step] * mult, rel=1e-9)
            assert beta1s[step][gi] == pytest.approx(ref_b1[step])
    # shape: lr starts at max/25, peaks at max at step pct_start * total - 1,
    # ends near max / (25 * 1e4); beta1 moves the other way (0.95 -> 0.85 -> 0.95)
    base = [lr[mults.index(1)] for lr in lrs]
    assert base[0] == pytest.approx(0.01 / 25)
    assert max(base) == pytest.approx(0.01) and base.index(max(base)) == 9
    assert base[-1] < 0.01 / 25 / 1e3
    b1 = [b[0] for b in beta1s]
    assert b1[0] == pytest.approx(0.95) and min(b1) == pytest.approx(0.85)


def test_onecycle_knobs_reach_torch():
    p = onecycle_params(
        onecycle_div_factor=10.0,
        onecycle_final_div_factor=100.0,
        onecycle_cycle_momentum=False,
        onecycle_anneal_strategy="linear",
    )
    opt, _, lrs, beta1s = run(p, steps_per_epoch=5)
    i = [g["lr_mult"] or 1 for g in opt.param_groups].index(1)
    assert lrs[0][i] == pytest.approx(0.001)
    assert all(b[i] == 0.9 for b in beta1s)  # beta1 left at params["beta1"]
    # the lr of the last optimizer step is max / (10 * 100) (the lr after the
    # final scheduler step is torch's extrapolation and is never used)
    assert lrs[-1][i] == pytest.approx(1e-5)


def test_onecycle_budget_is_epochs_times_steps():
    # exactly train_epochs_max * steps_per_epoch steps run; one more is an error
    _, sched, _, _ = run(onecycle_params(), steps_per_epoch=7)
    assert sched.total_steps == 28
    with pytest.raises(ValueError):
        sched.step()


def test_onecycle_rejects_warmup_steps():
    p = onecycle_params(warmup_steps=5)
    opt = science.make_optimizer(model(), p)
    with pytest.raises(ValueError, match="warmup_steps"):
        science.make_scheduler(opt, p, 10)


def test_onecycle_state_dict_resumes_exactly():
    p = onecycle_params()
    _, _, full, _ = run(p, steps_per_epoch=5)
    opt, sched, first, _ = run(p, steps_per_epoch=5, n=7)
    state = sched.state_dict(), opt.state_dict()
    m2 = model()
    opt2 = science.make_optimizer(m2, p)
    sched2 = science.make_scheduler(opt2, p, 5)
    opt2.load_state_dict(state[1])
    sched2.load_state_dict(state[0])
    rest = []
    for _ in range(13):
        rest.append([g["lr"] for g in opt2.param_groups])
        opt2.step()
        sched2.step()
    assert first + rest == full


def test_lr_range_is_geometric_from_min_to_max():
    p = {
        "optimizer": "adamw",
        "schedule": "lr_range",
        "learning_rate_max": 0.1,
        "learning_rate_min": 1e-5,
        "weight_decay_rules": RULES,
        "train_epochs_max": 1,
    }
    opt, _, lrs, _ = run(p, steps_per_epoch=9)
    assert type(opt) is torch.optim.AdamW
    i = [g["lr_mult"] or 1 for g in opt.param_groups].index(1)
    j = [g["lr_mult"] or 1 for g in opt.param_groups].index(0.1)
    base = [lr[i] for lr in lrs]
    assert base[0] == pytest.approx(1e-5) and base[-1] == pytest.approx(0.1)
    ratios = [math.log(b / a) for a, b in zip(base, base[1:])]
    assert ratios == pytest.approx([math.log(1e4) / 8] * 8)
    assert [lr[j] for lr in lrs] == pytest.approx([0.1 * b for b in base])


# -- end to end: hound_train_pl on the toy E022-style model -----------------------

pl_parity = pytest.importorskip(
    "tests.test_lightning_parity", reason="pytorch_lightning overlay not on PYTHONPATH"
)
from tests import lightning_helpers as H  # noqa: E402


def e022_onecycle(tmp_path):
    dirs = [H.qmap_data(tmp_path / "q1"), H.qmap_data(tmp_path / "q2")]
    p = H.e022_tree(H.params(epochs=3), tmp_path, dirs[0], weighted=False)
    p["train"].pop("warmup_steps")
    p["train"].update(
        {"schedule": "onecycle", "learning_rate": 0.01, "onecycle_pct_start": 0.3}
    )
    return p, dirs


def epoch_lrs(out):
    return [
        float(line.rsplit("lr: ", 1)[1])
        for line in (out / "log.txt").read_text().splitlines()
        if line.startswith("Epoch")
    ]


def test_hound_train_pl_onecycle_runs_full_budget(tmp_path):
    p, dirs = e022_onecycle(tmp_path)
    pf = H.write_params(tmp_path, p, "p")
    out = pl_parity.run_pl(tmp_path / "out", pf, *dirs)
    assert (out / "COMPLETE").exists()
    ckpt = pl_parity.load(out / "last.ckpt")
    sched = ckpt["scheduler"]
    assert sched["last_epoch"] == sched["total_steps"]  # every scheduled step taken
    # lr after each epoch's last scheduler step (the last one is torch's one-step
    # extrapolation past the budget, visible on 6 steps, negligible on 1e5)
    lrs = epoch_lrs(out)
    assert len(lrs) == 3 and lrs[0] > lrs[1] > lrs[2]


def test_hound_train_pl_onecycle_resumes_exactly(tmp_path, monkeypatch):
    p, dirs = e022_onecycle(tmp_path)
    p["train"]["checkpoint_every_steps"] = 3
    pf = H.write_params(tmp_path, p, "p")
    out = tmp_path / "resumed"
    monkeypatch.setenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", "2")  # mid-epoch
    with pytest.raises(pl_parity.SimulatedInterrupt):
        pl_parity.run_pl(out, pf, *dirs)
    monkeypatch.delenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES")
    pl_parity.run_pl(out, pf, *dirs)
    ref = pl_parity.run_pl(tmp_path / "ref", pf, *dirs)
    pl_parity.same_run(out, ref)
    a, b = pl_parity.load(out / "last.ckpt"), pl_parity.load(ref / "last.ckpt")
    assert a["scheduler"] == b["scheduler"]
