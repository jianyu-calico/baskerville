"""Training on a subset of windows: SeqDataset.restrict and hound_train's train.train_windows."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from baskerville.dataset import SeqDataset
from baskerville.loss_weights import rows_in_bed
from baskerville.scripts import hound_train
from tests.test_output_loss_weights import make_data, model_state, same, tiny_params


@pytest.fixture
def data_dir(tmp_path):
    return make_data(tmp_path / "data")


def train_rows(data_dir):
    """sequences.bed rows of the training fold for --fold 0 (fold2), in zarr order."""
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    return bed[bed[3] == "fold2"]


def test_restrict_maps_items_and_seq_indexes(data_dir):
    full = SeqDataset(str(data_dir), "train", fold=0)
    sub = SeqDataset(str(data_dir), "train", fold=0)
    keep = np.array([2, 0])
    sub.restrict(keep)
    assert len(sub) == 2
    assert sub.seq_indexes.tolist() == full.seq_indexes[keep].tolist()
    for i, k in enumerate(keep):
        a, b = sub[i], full[int(k)]
        assert torch.equal(a.sequence, b.sequence)
        assert torch.equal(a.coverage_targets, b.coverage_targets)
        assert int(a.seq_index) == int(b.seq_index) == int(full.seq_indexes[k])


def test_restrict_composes_and_validates(data_dir):
    full = SeqDataset(str(data_dir), "train", fold=0)
    ds = SeqDataset(str(data_dir), "train", fold=0)
    ds.restrict([3, 1, 2])
    ds.restrict([2, 0])  # -> original examples 2, 3
    assert ds.example_rows.tolist() == [2, 3]
    assert ds.seq_indexes.tolist() == full.seq_indexes[[2, 3]].tolist()
    for bad in ([], [0, 0], [5], [-1]):
        with pytest.raises(ValueError):
            SeqDataset(str(data_dir), "train", fold=0).restrict(bad)


def test_rows_in_bed_after_restrict(data_dir, tmp_path):
    ds = SeqDataset(str(data_dir), "train", fold=0)
    ds.restrict([1, 3])
    rows = ds.seqs_bed.iloc[ds.seq_indexes]
    bed = tmp_path / "one.bed"
    rows.iloc[[1]][["chrom", "start", "end"]].to_csv(bed, sep="\t", header=False, index=False)
    assert rows_in_bed(ds, bed).tolist() == [1]
    assert rows_in_bed(ds, bed, invert=True).tolist() == [0]


def run(tmp_path, data_dir, name, seed=1, train_windows=None, sample_weights=None, epochs=2):
    params = tiny_params(epochs)
    params["train"]["seed"] = seed
    if train_windows is not None:
        params["train"]["train_windows"] = train_windows
    if sample_weights is not None:
        params["train"]["loss_weights"] = {"sample_weights": str(sample_weights)}
    pf = tmp_path / f"{name}.json"
    pf.write_text(json.dumps(params))
    out = tmp_path / name
    hound_train.main(["-o", str(out), "--fold", "0", str(pf), str(data_dir)])
    return out


def drop_train_windows(data_dir, root, drop):
    """A copy of data_dir whose training fold (fold2) lacks the windows at positions ``drop``."""
    shutil.copytree(data_dir, root)
    bed = pd.read_csv(root / "sequences.bed", sep="\t", header=None)
    idx = np.flatnonzero(bed[3].to_numpy() == "fold2")
    bed = bed.drop(index=idx[list(drop)])
    bed.to_csv(root / "sequences.bed", sep="\t", header=False, index=False)
    path = str(root / "examples" / "fold2.zarr")
    src = zarr.open_group(path, mode="r")
    keep = [i for i in range(src["sequence"].shape[0]) if i not in set(drop)]
    seqs, targets = src["sequence"][:][keep], src["target"][:][keep]
    shutil.rmtree(path)
    g = zarr.open_group(path, mode="w")
    g.create_array("sequence", data=seqs)
    g.create_array("target", data=targets)
    return root


def write_bed(rows, path):
    rows[[0, 1, 2]].to_csv(path, sep="\t", header=False, index=False)
    return path


def test_subset_training_equals_training_on_reduced_data(tmp_path, data_dir):
    rows = train_rows(data_dir)
    keep_bed = write_bed(rows.iloc[[0, 2, 3]], tmp_path / "keep.bed")
    sub = run(tmp_path, data_dir, "sub", train_windows={"bed": str(keep_bed)})
    reduced = drop_train_windows(data_dir, tmp_path / "reduced", [1])
    ref = run(tmp_path, reduced, "ref")
    assert same(model_state(sub), model_state(ref))
    written = pd.read_csv(sub / "train_windows.bed", sep="\t", header=None)
    assert written.values.tolist() == rows.iloc[[0, 2, 3]][[0, 1, 2]].values.tolist()
    # exclude_bed selects the same subset
    drop_bed = write_bed(rows.iloc[[1]], tmp_path / "drop.bed")
    ex = run(tmp_path, data_dir, "ex", train_windows={"exclude_bed": str(drop_bed)})
    assert same(model_state(ex), model_state(ref))


def test_all_windows_selected_is_unchanged(tmp_path, data_dir):
    base = run(tmp_path, data_dir, "base")
    all_bed = write_bed(train_rows(data_dir), tmp_path / "all.bed")
    allw = run(tmp_path, data_dir, "all", train_windows={"bed": str(all_bed)})
    assert same(model_state(base), model_state(allw))
    sub_bed = write_bed(train_rows(data_dir).iloc[[0, 1]], tmp_path / "two.bed")
    sub = run(tmp_path, data_dir, "two", train_windows={"bed": str(sub_bed)})
    assert not same(model_state(base), model_state(sub))


def test_sample_weights_normalise_over_kept_windows(tmp_path, data_dir):
    """Weights 2 on the kept windows and 100 on a dropped one: after the subset, the kept
    windows' weights are all equal, so they normalise to 1 and training matches the
    unweighted subset run."""
    rows = train_rows(data_dir)
    keep_bed = write_bed(rows.iloc[[0, 2, 3]], tmp_path / "keep.bed")
    sw = rows[[0, 1, 2]].copy()
    sw.columns = ["chrom", "start", "end"]
    sw["weight"] = [2.0, 100.0, 2.0, 2.0]
    sw_file = tmp_path / "sw.tsv"
    sw.to_csv(sw_file, sep="\t", index=False)
    a = run(tmp_path, data_dir, "plain", train_windows={"bed": str(keep_bed)})
    b = run(tmp_path, data_dir, "weighted", train_windows={"bed": str(keep_bed)}, sample_weights=sw_file)
    assert same(model_state(a), model_state(b))


def test_train_windows_errors(tmp_path, data_dir):
    empty = tmp_path / "none.bed"
    pd.DataFrame([("chr9", 0, 1)]).to_csv(empty, sep="\t", header=False, index=False)
    with pytest.raises(ValueError, match="match no window"):
        run(tmp_path, data_dir, "empty", train_windows={"bed": str(empty)})
    with pytest.raises(ValueError, match="selects no training windows"):
        run(tmp_path, data_dir, "empty2", train_windows={"bed": str(empty), "strict": False})


# -- follow-ups from the independent check (2026-11-29) --------------------------


def test_unmatched_bed_rows_raise_unless_not_strict(tmp_path, data_dir, capsys):
    rows = train_rows(data_dir)
    # exclude_bed with misnamed chromosomes would exclude nothing
    mis = rows.iloc[[1]][[0, 1, 2]].copy()
    mis[0] = mis[0].str.removeprefix("chr")
    mb = tmp_path / "mis.bed"
    mis.to_csv(mb, sep="\t", header=False, index=False)
    with pytest.raises(ValueError, match="match no window"):
        run(tmp_path, data_dir, "mis", train_windows={"exclude_bed": str(mb)})
    # a bed with one good row and one row of another split
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    mixed = pd.concat([rows.iloc[[0, 2]], bed[bed[3] == "fold1"].iloc[[0]]])
    kb = write_bed(mixed, tmp_path / "mixed.bed")
    with pytest.raises(ValueError, match="1 rows of bed"):
        run(tmp_path, data_dir, "mixed", train_windows={"bed": str(kb)})
    out = run(tmp_path, data_dir, "lenient", train_windows={"bed": str(kb), "strict": False})
    assert "match no window" in capsys.readouterr().out
    assert len(pd.read_csv(out / "train_windows.bed", sep="\t", header=None)) == 2


def test_resume_checks_the_window_subset(tmp_path, data_dir):
    rows = train_rows(data_dir)
    a = write_bed(rows.iloc[[0, 2, 3]], tmp_path / "a.bed")
    b = write_bed(rows.iloc[[0, 1]], tmp_path / "b.bed")
    full = run(tmp_path, data_dir, "full", train_windows={"bed": str(a)}, epochs=3)
    run(tmp_path, data_dir, "res", train_windows={"bed": str(a)}, epochs=1)
    with pytest.raises(ValueError, match="train_windows differ"):
        run(tmp_path, data_dir, "res", train_windows={"bed": str(b)}, epochs=3)
    with pytest.raises(ValueError, match="trained on all windows"):
        run(tmp_path, data_dir, "allrun", epochs=1)
        run(tmp_path, data_dir, "allrun", train_windows={"bed": str(a)}, epochs=3)
    res = run(tmp_path, data_dir, "res", train_windows={"bed": str(a)}, epochs=3)
    assert same(model_state(full), model_state(res))
    ck = torch.load(res / "checkpoint.pth", map_location="cpu")
    assert ck["train_windows_digest"][0] is not None


def test_filtered_windows_are_labelled_in_class_counts(tmp_path, data_dir):
    from tests.test_online_weights import ONES, params_for

    rows = train_rows(data_dir)
    keep = write_bed(rows.iloc[[0, 1]], tmp_path / "keep.bed")
    p = params_for(tmp_path, data_dir, table=ONES, epochs=1, meta=False)
    p["train"]["train_windows"] = {"bed": str(keep)}
    pf = tmp_path / "f.json"
    pf.write_text(json.dumps(p))
    out = tmp_path / "f"
    hound_train.main(["-o", str(out), "--fold", "0", str(pf), str(data_dir)])
    cw = pd.read_csv(out / "class_weights_ds0.tsv", sep="\t")
    assert "filtered_bins" in cw and cw.filtered_bins.sum() > 0
    assert "held_out_bins" not in cw or cw.held_out_bins.sum() == 0


def test_exclude_bed_rows_of_other_splits_are_fine_in_strict_mode(tmp_path, data_dir):
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    rows = train_rows(data_dir)
    ex = write_bed(pd.concat([rows.iloc[[1]], bed[bed[3] == "fold1"].iloc[[0]]]), tmp_path / "ex.bed")
    out = run(tmp_path, data_dir, "ex_other", train_windows={"exclude_bed": str(ex)})
    assert len(pd.read_csv(out / "train_windows.bed", sep="\t", header=None)) == 3


def test_rejected_resume_keeps_train_windows_bed_and_old_checkpoints_resume(tmp_path, data_dir, capsys):
    rows = train_rows(data_dir)
    a = write_bed(rows.iloc[[0, 2, 3]], tmp_path / "a.bed")
    b = write_bed(rows.iloc[[0, 1]], tmp_path / "b.bed")
    out = run(tmp_path, data_dir, "res", train_windows={"bed": str(a)}, epochs=1)
    before = (out / "train_windows.bed").read_text()
    with pytest.raises(ValueError, match="train_windows differ"):
        run(tmp_path, data_dir, "res", train_windows={"bed": str(b)}, epochs=3)
    assert (out / "train_windows.bed").read_text() == before
    # a checkpoint written before digests were saved: resume with a warning
    ck = torch.load(out / "checkpoint.pth", map_location="cpu", weights_only=False)
    del ck["train_windows_digest"]
    torch.save(ck, out / "checkpoint.pth")
    run(tmp_path, data_dir, "res", train_windows={"bed": str(a)}, epochs=2)
    assert "no train_windows digest" in capsys.readouterr().out
