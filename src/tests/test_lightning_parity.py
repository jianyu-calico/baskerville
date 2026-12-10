"""hound_train_pl on one device reproduces hound_train (the key test), resumes exactly,
and writes checkpoints the scorer can load.

CPU, toy data and model, seeded: with identical data order and init the two paths
give bit-identical per-epoch logs, metrics, best models, final weights and optimizer
state. (On GPUs, nondeterministic kernels make runs only close, not identical.)
"""

import re
import shutil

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
    elif name in ("tree_qmap", "tree_qmap_weighted"):
        data = H.qmap_data(tmp_path / "q1")
        dirs = [data, H.qmap_data(tmp_path / "q2")]
        H.e022_tree(p, tmp_path, data, weighted=name == "tree_qmap_weighted")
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
    "tree_qmap",
    "tree_qmap_weighted",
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
    # one file holds the whole save; no rank files left behind
    assert not list(out.glob("last.rank*")) and not list(ref.glob("last.rank*"))


def kill_mid_save(out, pf, data, monkeypatch, k):
    monkeypatch.setenv("BASKERVILLE_PL_TEST_KILL_MID_SAVE", str(k))
    with pytest.raises(SimulatedInterrupt, match="killed during save"):
        run_pl(out, pf, data)
    monkeypatch.delenv("BASKERVILLE_PL_TEST_KILL_MID_SAVE")


def stop_after(out, pf, data, monkeypatch, k):
    monkeypatch.setenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES", str(k))
    with pytest.raises(SimulatedInterrupt, match="stopped after save"):
        run_pl(out, pf, data)
    monkeypatch.delenv("BASKERVILLE_PL_TEST_STOP_AFTER_SAVES")


def resumable_setup(tmp_path):
    # 2 steps per epoch, a save every 3 steps and at each epoch end: saves 1 (epoch 0
    # end), 2 (step 3), 3 (epoch 1 end), 4 (step 6 = epoch 2's last step), 5 (epoch 2 end)
    p = H.schedule_free(H.params(epochs=3))
    p["train"]["checkpoint_every_steps"] = 3
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, p, "p")
    return pf, data


def same_run(out, ref):
    assert log_lines(out) == log_lines(ref)
    assert (out / "metrics.tsv").read_text() == (ref / "metrics.tsv").read_text()
    a, b = load(out / "last.ckpt"), load(ref / "last.ckpt")
    same_tensors(a["model"], b["model"])
    same_optimizer(a["optimizer"], b["optimizer"])
    same_tensors(load(out / "model_best.pth"), load(ref / "model_best.pth"))


@pytest.mark.parametrize("kill_in_save", [1, 2, 3, 4, 5])
def test_kill_during_a_save_resumes_from_the_previous_one(
    tmp_path, monkeypatch, kill_in_save
):
    """A kill after the rank state is written but before last.ckpt: resume uses the
    previous save (or starts over, for the first) and ends as an uninterrupted run."""
    pf, data = resumable_setup(tmp_path)
    out = tmp_path / "out"
    kill_mid_save(out, pf, data, monkeypatch, kill_in_save)
    if kill_in_save == 1:
        assert not (out / "last.ckpt").exists()
    run_pl(out, pf, data)
    same_run(out, run_pl(tmp_path / "ref", pf, data))


def test_stop_after_odd_save_then_kill_mid_save(tmp_path, monkeypatch):
    """(checker, 2026-12-04) resume from save 3, then a kill inside the next save, then
    two kills in a row: each resume continues from the last complete save."""
    pf, data = resumable_setup(tmp_path)
    out = tmp_path / "out"
    stop_after(out, pf, data, monkeypatch, 3)
    kill_mid_save(out, pf, data, monkeypatch, 1)
    assert load(out / "last.ckpt")["save_id"] == "4-1"  # save 3 (epoch 1 end, step 4)
    kill_mid_save(out, pf, data, monkeypatch, 1)
    run_pl(out, pf, data)
    same_run(out, run_pl(tmp_path / "ref", pf, data))


@pytest.mark.parametrize("save", [1, 2, 3, 4])
def test_any_copy_of_last_ckpt_alone_resumes(tmp_path, monkeypatch, save):
    """What an upload-only sync can leave in the bucket: an older last.ckpt next to
    newer logs and files, and leftovers of the next save (its pending rank file, .tmp
    files). last.ckpt alone is a complete save: resuming from it is exact."""
    pf, data = resumable_setup(tmp_path)
    snap = tmp_path / "snap"
    stop_after(snap, pf, data, monkeypatch, save)
    later = tmp_path / "later"
    stop_after(later, pf, data, monkeypatch, save + 1)
    bucket = tmp_path / "bucket"
    shutil.copytree(later, bucket)  # newer logs and model_best files
    shutil.copy(snap / "last.ckpt", bucket / "last.ckpt")  # the older save
    (bucket / "last.rank0.pending.pt").write_bytes(b"torn")
    (bucket / "last.ckpt.tmp").write_bytes(b"torn")
    run_pl(bucket, pf, data)
    same_run(bucket, run_pl(tmp_path / "ref", pf, data))
    assert not list(bucket.glob("last.rank*"))


def test_resume_refuses_a_rank_state_of_another_save(tmp_path, monkeypatch):
    pf, data = resumable_setup(tmp_path)
    out = tmp_path / "out"
    stop_after(out, pf, data, monkeypatch, 2)
    s = load(out / "last.ckpt")
    s["ranks"][0]["save_id"] = "0-0"
    torch.save(s, out / "last.ckpt")
    with pytest.raises(ValueError, match="state is save"):
        run_pl(out, pf, data)


def test_resume_of_a_per_save_named_checkpoint(tmp_path, monkeypatch):
    """Checkpoints from c698392 and earlier (last.rank{r}.{save_id}.pt beside a
    last.ckpt without "ranks") still resume exactly; the old file is then removed."""
    pf, data = resumable_setup(tmp_path)
    out = tmp_path / "out"
    stop_after(out, pf, data, monkeypatch, 2)
    s = load(out / "last.ckpt")
    torch.save(s.pop("ranks")[0], out / f"last.rank0.{s['save_id']}.pt")
    torch.save(s, out / "last.ckpt")
    run_pl(out, pf, data)
    same_run(out, run_pl(tmp_path / "ref", pf, data))
    assert not list(out.glob("last.rank*"))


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


def test_model_best_reproduces_logged_validation(tmp_path):
    """model_best.pth is the epoch-end (schedule-free eval point) model: equal to the
    model in last.ckpt after a 1-epoch run, loadable with SeqNN.restore (strict), and
    the restored model reproduces the logged validation loss and r."""
    from baskerville.dataset import SeqDataset
    from baskerville.lightning import science
    from baskerville.metrics import DatasetMetrics

    data = H.make_data(tmp_path / "data")
    p = H.schedule_free(H.params(epochs=1))
    pf = H.write_params(tmp_path, p, "p")
    out = run_pl(tmp_path / "out", pf, data)
    state = load(out / "model_best.pth")
    assert not any(k.startswith("_orig_mod.") for k in state)
    same_tensors(state, load(out / "last.ckpt")["model"])
    m = SeqNN(p["model"])
    m.restore(str(out / "model_best.pth"))  # strict
    m.model.eval()
    valid = SeqDataset(str(data), "valid", mode="eval", fold=0)
    loss_fn = science.build_loss_fn(p["train"])
    dm = DatasetMetrics(True, False, valid.num_targets, None, "cpu")
    loader = torch.utils.data.DataLoader(
        valid, batch_size=p["train"]["batch_size"], collate_fn=science.BatchData.collate
    )
    with torch.no_grad():
        for bd in loader:
            x, y, *_ = science.unpack_batch(bd, "cpu")
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                yh = m.model(x, 0)
                loss = loss_fn(yh.coverage, y)
            dm.update(yh, y, None, None, loss, x.shape[0])
    got = dm.compute()
    logged = dict(
        (k, float(v))
        for k, v in re.findall(r"(valid_\w+): (-?\d+\.\d+)", log_lines(out)[1])
    )
    assert got["loss"] == pytest.approx(logged["valid_loss"], abs=1e-5)
    assert got["r"] == pytest.approx(logged["valid_r"], abs=1e-4)


def test_compile_runs_and_stays_close(tmp_path):
    """torch.compile (model and loss, as the small/full configs use): runs, and gives
    the eager run's results to bf16 kernel-fusion precision."""
    data = H.make_data(tmp_path / "data")
    outs = {}
    for c in (False, True):
        p = H.schedule_free(H.params(epochs=2))
        p["train"]["compile"] = c
        pf = H.write_params(tmp_path, p, f"c{int(c)}")
        outs[c] = run_pl(tmp_path / f"c{int(c)}", pf, data)
    a, b = load(outs[False] / "model_best.pth"), load(outs[True] / "model_best.pth")
    assert sorted(a) == sorted(b)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0.05, atol=1e-2)
    la = [ln for ln in log_lines(outs[False]) if "valid_loss" in ln]
    lb = [ln for ln in log_lines(outs[True]) if "valid_loss" in ln]
    for x, y in zip(la, lb):
        va = float(re.search(r"valid_loss: (\S+)", x).group(1))
        vb = float(re.search(r"valid_loss: (\S+)", y).group(1))
        assert va == pytest.approx(vb, rel=1e-3)


def test_early_stopped_run_stays_stopped(tmp_path):
    data = H.make_data(tmp_path / "data")
    p = H.params(
        epochs=6, patience=0, learning_rate=0.0
    )  # no improvement after epoch 0
    pf = H.write_params(tmp_path, p, "p")
    out = run_pl(tmp_path / "out", pf, data)
    before = log_lines(out)
    assert '"early_stop"' in (out / "COMPLETE").read_text()
    run_pl(out, pf, data)
    assert log_lines(out) == before
    assert '"early_stop"' in (out / "COMPLETE").read_text()


def test_single_device_under_torchrun_env(tmp_path, monkeypatch):
    """The Flyte runner starts tasks under torchrun (nproc 1 for 1 GPU): the command
    inherits RANK / WORLD_SIZE / TORCHELASTIC_RUN_ID etc.; a 1-device run must work."""
    for k, v in {
        "TORCHELASTIC_RUN_ID": "test",
        "RANK": "0",
        "LOCAL_RANK": "0",
        "GROUP_RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29533",
    }.items():
        monkeypatch.setenv(k, v)
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, H.params(epochs=1), "p")
    out = run_pl(tmp_path / "out", pf, data)
    assert (out / "COMPLETE").exists()


def test_multi_device_needs_lr_rule(tmp_path):
    data = H.make_data(tmp_path / "data")
    pf = H.write_params(tmp_path, H.params(), "p")
    with pytest.raises(SystemExit):
        run_pl(tmp_path / "out", pf, data, extra=("--devices", "2"))


def test_loader_out_of_order_trains_every_batch(tmp_path):
    """train.loader_in_order false (2 workers): the loader is built unordered, the run
    completes, and each epoch still trains on every batch (same step count as in order)."""
    seen = []
    orig = torch.utils.data.DataLoader.__init__

    def spy(self, *a, **kw):
        seen.append(kw.get("in_order", True))
        orig(self, *a, **kw)

    data = H.make_data(tmp_path / "data")
    runs = {}
    for flag in (True, False):
        p = H.schedule_free(H.params(epochs=2))
        p["train"]["num_workers"] = 2
        p["train"]["loader_in_order"] = flag
        pf = H.write_params(tmp_path, p, f"p{flag}")
        seen.clear()
        torch.utils.data.DataLoader.__init__ = spy
        try:
            out = run_pl(tmp_path / f"o{flag}", pf, data)
        finally:
            torch.utils.data.DataLoader.__init__ = orig
        assert (out / "COMPLETE").exists()
        assert (False in seen) == (not flag)
        runs[flag] = load(out / "last.ckpt")
    for key in ("global_step", "position"):
        a, b = runs[True].get(key), runs[False].get(key)
        assert a == b, (key, a, b)


def test_blosc_threads_worker_init(tmp_path):
    """train.blosc_threads: workers get the init (numcodecs use_threads True, n threads);
    the run completes and equals the run without it (decoding threads don't change data)."""
    import numcodecs.blosc as nb

    from baskerville.lightning.module import blosc_worker_init

    before = (nb.use_threads, nb.get_nthreads())
    try:
        blosc_worker_init(3, 0)
        assert nb.use_threads is True and nb.get_nthreads() == 3
    finally:
        nb.use_threads = before[0]
        nb.set_nthreads(before[1])

    data = H.make_data(tmp_path / "data")
    outs = {}
    for n in (None, 2):
        p = H.schedule_free(H.params(epochs=2))
        p["train"]["num_workers"] = 2
        if n:
            p["train"]["blosc_threads"] = n
        pf = H.write_params(tmp_path, p, f"b{n}")
        outs[n] = run_pl(tmp_path / f"b{n}", pf, data)
    assert log_lines(outs[None]) == log_lines(outs[2])
    same_tensors(load(outs[None] / "model_best.pth"), load(outs[2] / "model_best.pth"))
