"""hound_train_pl with DDP on 2 CPU processes (gloo), launched as in production
(``python -m baskerville.scripts.hound_train_pl --devices 2``)."""

import os
import re
import subprocess
import sys

import pytest

pytest.importorskip(
    "pytorch_lightning", reason="pytorch_lightning overlay not on PYTHONPATH"
)

from baskerville.seqnn import SeqNN  # noqa: E402
from tests import lightning_helpers as H  # noqa: E402
from tests.test_lightning_parity import load, log_lines, same_optimizer, same_tensors  # noqa: E402

NUM = re.compile(r"(\w+): (-?\d+\.\d+)")


def run_ddp(out, pf, *data, devices=2, env_extra=None, check=True):
    env = dict(os.environ, **(env_extra or {}))
    env.setdefault("PYTHONPATH", os.pathsep.join(sys.path))
    cmd = [
        sys.executable,
        "-m",
        "baskerville.scripts.hound_train_pl",
        "-o",
        str(out),
        "--fold",
        "0",
        "--accelerator",
        "cpu",
        "--devices",
        str(devices),
        str(pf),
        *map(str, data),
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    if check and r.returncode != 0:
        raise AssertionError(
            f"exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
        )
    return r


def numbers(out):
    """Per epoch line, the metric values (train_loss, valid_r, ...)."""
    return [
        dict((k, float(v)) for k, v in NUM.findall(line))
        for line in log_lines(out)
        if "Data" in line
    ]


def ddp_params(**train):
    # bf16 as in every config (baskerville's fp16 one-hot input needs autocast)
    return H.no_batchnorm(H.params(epochs=3, multi_gpu_lr_rule="none", **train))


def test_two_ranks_of_one_equal_one_rank_of_two(tmp_path):
    """Global batch 2 either way (same examples per step): DDP's averaged gradient is
    the gradient of the global-batch mean, and the sharded validation metrics are the
    whole-set metrics. BatchNorm-free model (per-rank batch statistics differ by design)."""
    data = H.make_data(tmp_path / "data")
    one = H.write_params(tmp_path, ddp_params(batch_size=2), "one")
    two = H.write_params(tmp_path, ddp_params(batch_size=1), "two")
    out1 = tmp_path / "w1"
    run_ddp(out1, one, data, devices=1)
    out2 = tmp_path / "w2"
    run_ddp(out2, two, data, devices=2)
    a, b = load(out1 / "last.ckpt")["model"], load(out2 / "last.ckpt")["model"]
    diffs = {
        k: (a[k] - b[k]).abs().max().item() / (a[k].abs().max().item() + 1e-12)
        for k in a
    }
    print("max relative weight differences:", diffs)
    assert max(diffs.values()) < 1e-2  # bf16 batched vs unbatched convs; seen 2.2e-3
    n1, n2 = numbers(out1), numbers(out2)
    assert len(n1) == len(n2) == 3
    for e1, e2 in zip(n1, n2):
        # logged loss = sum of batch-mean losses / examples (baskerville), so it
        # scales with 1 / per-rank batch: x2 for batch 1 vs 2
        for key in ("valid_loss", "train_loss"):
            assert 2 * e1[key] == pytest.approx(e2[key], rel=2e-3), key
        assert e1["valid_r2"] == pytest.approx(e2["valid_r2"], abs=2e-3)
        assert e1["valid_r"] == pytest.approx(e2["valid_r"], abs=1e-2)  # r ~ 0 here


@pytest.mark.parametrize("stop_after", [1, 2, 4])
def test_ddp_resume_is_exact(tmp_path, stop_after):
    """Schedule-free + BatchNorm + bf16 on 2 ranks; killed after save k: 1 = epoch 0
    end, 2 = mid-epoch 1, 4 = after epoch 2's last step, before its end (2 steps per
    epoch, a save every 3 steps and at each epoch end)."""
    data = H.make_data(tmp_path / "data")
    p = H.schedule_free(H.params(epochs=3, multi_gpu_lr_rule="none", batch_size=1))
    p["train"]["checkpoint_every_steps"] = 3
    pf = H.write_params(tmp_path, p, "p")
    ref = tmp_path / "ref"
    run_ddp(ref, pf, data)
    out = tmp_path / "resumed"
    env = {"BASKERVILLE_PL_TEST_STOP_AFTER_SAVES": str(stop_after)}
    r = run_ddp(out, pf, data, env_extra=env, check=False)
    assert r.returncode != 0 and "SimulatedInterrupt" in r.stderr
    assert not list(out.glob("last.rank*"))  # the killed run's state is in last.ckpt
    run_ddp(out, pf, data)
    assert log_lines(out) == log_lines(ref)
    a, b = load(out / "last.ckpt"), load(ref / "last.ckpt")
    same_tensors(a["model"], b["model"])
    same_optimizer(a["optimizer"], b["optimizer"])
    same_tensors(load(out / "model_best.pth"), load(ref / "model_best.pth"))
    # both ranks' state inside last.ckpt, no rank files (the bucket sync only uploads)
    assert len(load(ref / "last.ckpt")["ranks"]) == 2 and not list(
        ref.glob("last.rank*")
    )


@pytest.mark.parametrize("k", [2, 3])
def test_ddp_kill_mid_save(tmp_path, k):
    """(checker, 2026-12-04) 2 ranks, a save every step, killed inside save k (after
    the pending rank files, before last.ckpt): the resumed run equals an uninterrupted one."""
    p = ddp_params(checkpoint_every_steps=1)
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, p, "p")
    out, ref = tmp_path / "out", tmp_path / "ref"
    r = run_ddp(
        out,
        pf,
        data,
        env_extra={"BASKERVILLE_PL_TEST_KILL_MID_SAVE": str(k)},
        check=False,
    )
    assert r.returncode != 0 and "killed during save" in r.stderr
    run_ddp(out, pf, data)
    run_ddp(ref, pf, data)
    assert log_lines(out) == log_lines(ref)
    a, b = load(out / "last.ckpt"), load(ref / "last.ckpt")
    same_tensors(a["model"], b["model"])
    same_optimizer(a["optimizer"], b["optimizer"])
    same_tensors(load(out / "model_best.pth"), load(ref / "model_best.pth"))
    assert not list(out.glob("last.rank*"))


def test_uneven_validation_shards_equal_one_process(tmp_path):
    """lr 0 (the model stays at its init): validation metrics from 3 ranks with uneven
    shards (1/2/1 windows) equal one process's. Batch 1, so the logged loss (sum of
    batch means / examples) is a plain mean either way."""
    data = H.make_data(tmp_path / "data")
    p = H.no_batchnorm(
        H.params(epochs=1, multi_gpu_lr_rule="none", batch_size=1, learning_rate=0.0)
    )
    pf = H.write_params(tmp_path, p, "p")
    out1, out3 = tmp_path / "w1", tmp_path / "w3"
    run_ddp(out1, pf, data, devices=1)
    run_ddp(out3, pf, data, devices=3)
    v1, v3 = numbers(out1)[0], numbers(out3)[0]
    for key in ("valid_loss", "valid_r2"):
        assert v1[key] == pytest.approx(v3[key], abs=2e-5), key
    # torchmetrics' Pearson is float32; at init the predictions are nearly constant
    # (spread ~1e-3 of their mean), so both the streaming and the cross-rank merge
    # lose precision: a synthetic check gave 1-process 4.9e-4 and 3-shard 2.4e-4
    # off float64 at that spread, both ~5e-7 at a realistic spread. Seen 2e-4 here.
    assert v1["valid_r"] == pytest.approx(v3["valid_r"], abs=1e-3)


def test_fewer_validation_windows_than_ranks_refused(tmp_path):
    data = H.make_data(tmp_path / "data")  # 4 validation windows
    p = H.params(epochs=1, multi_gpu_lr_rule="none", batch_size=1)
    pf = H.write_params(tmp_path, p, "p")
    r = run_ddp(tmp_path / "out", pf, data, devices=5, check=False)
    assert r.returncode != 0 and "fewer than the" in r.stderr


def test_ddp_world_size_change_needs_flag(tmp_path):
    data = H.make_data(tmp_path / "data")
    p = H.params(epochs=2, multi_gpu_lr_rule="none", batch_size=1)
    pf = H.write_params(tmp_path, p, "p")
    out = tmp_path / "out"
    run_ddp(
        out,
        pf,
        data,
        devices=2,
        env_extra={"BASKERVILLE_PL_TEST_STOP_AFTER_SAVES": "1"},
        check=False,
    )
    r = run_ddp(out, pf, data, devices=1, check=False)
    assert r.returncode != 0 and "allow_world_size_change" in r.stderr


def test_ddp_two_heads_and_model_best(tmp_path):
    """Two datasets (heads): every step is one dataset on all ranks; unused-head
    gradients are handled (find_unused_parameters). model_best loads strictly."""
    p = H.two_heads(
        H.schedule_free(H.params(epochs=2, multi_gpu_lr_rule="none", batch_size=1))
    )
    pf = H.write_params(tmp_path, p, "p")
    d1, d2 = H.make_data(tmp_path / "d1"), H.make_data(tmp_path / "d2")
    out = tmp_path / "out"
    run_ddp(out, pf, d1, d2)
    assert (out / "COMPLETE").exists()
    m = SeqNN(p["model"])
    m.restore(str(out / "model_best.pth"))
    assert len(numbers(out)) == 2 * 2  # 2 epochs x 2 datasets


def test_ddp_e022_tree_qmap_weights(tmp_path):
    """E022 lin09's loss (poisson_tree split_step, qmap proj per dataset) on two
    datasets with per-assay class + sample weights on dataset 0 only: 2 ranks of 1
    equal 1 rank of 2 (global batch 2, BatchNorm-free), and dataset 1 is unweighted."""
    d1 = H.qmap_data(tmp_path / "q1")
    d2 = H.qmap_data(tmp_path / "q2")

    def p(batch):
        q = H.e022_tree(H.params(epochs=2, multi_gpu_lr_rule="none"), tmp_path, d1)
        q["train"]["batch_size"] = batch
        return H.no_batchnorm(q)

    one = H.write_params(tmp_path, p(2), "one")
    two = H.write_params(tmp_path, p(1), "two")
    out1, out2 = tmp_path / "w1", tmp_path / "w2"
    run_ddp(out1, one, d1, d2, devices=1)
    run_ddp(out2, two, d1, d2, devices=2)
    for out in (out1, out2):
        assert (out / "COMPLETE").exists()
        assert (out / "class_weights_ds0.tsv").exists()
        assert not (out / "class_weights_ds1.tsv").exists()
    a, b = load(out1 / "last.ckpt")["model"], load(out2 / "last.ckpt")["model"]
    diffs = {
        k: (a[k] - b[k]).abs().max().item() / (a[k].abs().max().item() + 1e-12)
        for k in a
    }
    print("max relative weight differences:", max(diffs.values()))
    assert max(diffs.values()) < 1e-2
    n1, n2 = numbers(out1), numbers(out2)
    assert len(n1) == len(n2) == 2 * 2
    for e1, e2 in zip(n1, n2):
        assert e1["valid_r2"] == pytest.approx(e2["valid_r2"], abs=5e-3)
