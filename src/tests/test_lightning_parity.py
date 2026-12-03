"""hound_train_pl on one device reproduces hound_train (the key test), resumes exactly,
and writes checkpoints the scorer can load.

CPU, toy data and model, seeded: with identical data order and init the two paths
give bit-identical per-epoch logs, metrics, best models, final weights and optimizer
state. (On GPUs, nondeterministic kernels make runs only close, not identical.)
"""

import re

import pytest
import torch

pytest.importorskip(
    "pytorch_lightning", reason="pytorch_lightning overlay not on PYTHONPATH"
)

from baskerville.lightning.module import SimulatedInterrupt  # noqa: E402
from baskerville.scripts import hound_train, hound_train_pl  # noqa: E402
from baskerville.seqnn import SeqNN  # noqa: E402
from tests import lightning_helpers as H  # noqa: E402

TIME = re.compile(r" - \d+:\d\d:\d\d")


def run_bask(out, pf, *data):
    hound_train.main(["-o", str(out), "--fold", "0", str(pf), *map(str, data)])
    return out


def run_pl(out, pf, *data, extra=()):
    hound_train_pl.main(
        [
            "-o",
            str(out),
            "--fold",
            "0",
            "--accelerator",
            "cpu",
            *extra,
            str(pf),
            *map(str, data),
        ]
    )
    return out


def log_lines(out):
    return [TIME.sub("", line) for line in (out / "log.txt").read_text().splitlines()]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def same_tensors(a: dict, b: dict):
    assert sorted(a) == sorted(b)
    for k in a:
        assert torch.equal(a[k], b[k]), k


def same_optimizer(a: dict, b: dict):
    assert sorted(a["state"]) == sorted(b["state"])
    for i in a["state"]:
        for k, v in a["state"][i].items():
            if torch.is_tensor(v):
                assert torch.equal(v, b["state"][i][k]), (i, k)
            else:
                assert v == b["state"][i][k], (i, k)
    for ga, gb in zip(a["param_groups"], b["param_groups"]):
        skip = {"initial_lr"}  # Trainer's no-op LambdaLR under the free schedule
        assert {k: v for k, v in ga.items() if k not in skip} == {
            k: v for k, v in gb.items() if k not in skip
        }


def assert_parity(bask, pl):
    assert log_lines(bask) == log_lines(pl)
    assert (bask / "metrics.tsv").read_text() == (pl / "metrics.tsv").read_text()
    same_tensors(load(bask / "model_best.pth"), load(pl / "model_best.pth"))
    ck_b, ck_p = load(bask / "checkpoint.pth"), load(pl / "last.ckpt")
    same_tensors(ck_b["model"], ck_p["model"])
    same_optimizer(ck_b["optimizer"], ck_p["optimizer"])
    for name in (
        "class_weights_ds0.tsv",
        "deviation_loss.tsv",
        "deviation_loss_setup.json",
    ):
        if (bask / name).exists():
            assert (bask / name).read_text() == (pl / name).read_text(), name
    assert sorted(f.name for f in bask.glob("model_best*.pth")) == sorted(
        f.name for f in pl.glob("model_best*.pth")
    )
    assert (pl / "COMPLETE").exists()


def variant(name, tmp_path):
    """(params, data dirs) for one parity variant."""
    data = H.make_data(tmp_path / "data")
    p = H.params(epochs=3)
    dirs = [data]
    if (
        name == "schedule_free"
    ):  # AdamWScheduleFree, BatchNorm re-estimation, active clip, lr_mult
        H.schedule_free(p)
    elif name == "cosine":
        p["train"].update(
            {
                "optimizer": "adamw",
                "schedule": "cosine",
                "warmup_steps": 3,
                "learning_rate_max": 0.01,
                "learning_rate_min": 0.001,
            }
        )
    elif name == "weighted":  # per-assay class weights + per-window sample weights
        H.schedule_free(p)
        p["train"]["loss_weights"] = H.group_weights(tmp_path, data)
    elif name == "deviation":
        data = H.rna_data(tmp_path / "rna")
        dirs = [data]
        p["train"]["deviation_loss"] = H.deviation_config(tmp_path, data)
    elif name == "train_windows":
        p["train"]["train_windows"] = {"chroms": ["chr1"]}
    elif name == "two_heads":
        H.schedule_free(p)
        H.two_heads(p)
        dirs = [data, H.make_data(tmp_path / "data2")]
    elif name == "workers":
        p["train"]["num_workers"] = 2
    return p, dirs


VARIANTS = [
    "plain",
    "schedule_free",
    "cosine",
    "weighted",
    "deviation",
    "train_windows",
    "two_heads",
    "workers",
]


@pytest.mark.parametrize("name", VARIANTS)
def test_one_device_matches_hound_train(tmp_path, name):
    p, dirs = variant(name, tmp_path)
    pf = H.write_params(tmp_path, p, name)
    bask = run_bask(tmp_path / "bask", pf, *dirs)
    pl = run_pl(tmp_path / "pl", pf, *dirs)
    assert_parity(bask, pl)


def interrupted_run(tmp_path, monkeypatch, p, stop_after, name="resumed"):
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, p, name)
    out = tmp_path / name
    monkeypatch.setenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", str(stop_after))
    with pytest.raises(SimulatedInterrupt):
        run_pl(out, pf, data)
    assert not (out / "COMPLETE").exists()
    monkeypatch.delenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES")
    run_pl(out, pf, data)
    return out, data, pf


@pytest.mark.parametrize(
    "stop_after,label",
    [
        (1, "epoch boundary"),
        (2, "mid-epoch"),
        (4, "mid-epoch, after an epoch's last step"),
    ],
)
def test_resume_is_exact(tmp_path, monkeypatch, stop_after, label):
    # 4 train windows / batch 2 = 2 steps per epoch; a save every 3 steps and at each
    # epoch end: (epoch 0 end, step 2), step 3 (epoch 1 at 1), (epoch 1 end, step 4),
    # step 6 (epoch 2 after its last step, before its end), (epoch 2 end)
    p = H.schedule_free(H.params(epochs=3))
    p["train"]["checkpoint_every_steps"] = 3
    out, data, pf = interrupted_run(tmp_path, monkeypatch, p, stop_after)
    ref = run_pl(tmp_path / "ref", pf, data)
    assert log_lines(out) == log_lines(ref)
    assert (out / "metrics.tsv").read_text() == (ref / "metrics.tsv").read_text()
    same_tensors(load(out / "model_best.pth"), load(ref / "model_best.pth"))
    a, b = load(out / "last.ckpt"), load(ref / "last.ckpt")
    same_tensors(a["model"], b["model"])
    same_optimizer(a["optimizer"], b["optimizer"])
    assert len(list(out.glob("last.rank0.*.pt"))) == 1


def test_resume_refuses_changed_windows(tmp_path, monkeypatch):
    p = H.params(epochs=2)
    out, data, pf = interrupted_run(tmp_path, monkeypatch, p, 1)
    p["train"]["train_windows"] = {"chroms": ["chr1"]}
    pf2 = H.write_params(tmp_path, p, "changed")
    with pytest.raises(ValueError, match="train_windows"):
        run_pl(out, pf2, data)


def test_finished_run_resumes_to_nothing(tmp_path):
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, H.params(epochs=2), "p")
    out = run_pl(tmp_path / "out", pf, data)
    before = log_lines(out)
    run_pl(out, pf, data)
    assert log_lines(out) == before


def test_model_best_loads_in_seqnn(tmp_path):
    data = H.make_data(tmp_path / "data")
    p = H.schedule_free(H.params(epochs=2))
    p["train"]["compile"] = False
    pf = H.write_params(tmp_path, p, "p")
    out = run_pl(tmp_path / "out", pf, data)
    m = SeqNN(p["model"])
    m.restore(str(out / "model_best.pth"))  # strict
    state = load(out / "model_best.pth")
    assert not any(k.startswith("_orig_mod.") for k in state)
    same_tensors(m.model.state_dict(), state)


def test_multi_device_needs_lr_rule(tmp_path):
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, H.params(), "p")
    with pytest.raises(SystemExit):
        run_pl(tmp_path / "out", pf, data, extra=("--devices", "2"))
