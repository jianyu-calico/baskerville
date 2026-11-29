"""Independent reviewer checks for SeqDataset.restrict / train.train_windows (2026-11-29 check of bdcca86)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from baskerville.dataset import SeqDataset
from baskerville.scripts import hound_train
from tests.test_output_loss_weights import make_data, model_state, same, write_classes
from tests.test_online_weights import params_for, hook_spec
from tests.test_train_windows import drop_train_windows, train_rows, write_bed


@pytest.fixture
def data_dir(tmp_path):
    return make_data(tmp_path / "data")


def run(tmp_path, data_dir, name, params):
    pf = tmp_path / f"{name}.json"
    pf.write_text(json.dumps(params))
    out = tmp_path / name
    hound_train.main(["-o", str(out), "--fold", "0", str(pf), str(data_dir)])
    return out


def test_multi_zarr_items_and_bin_labels(data_dir, tmp_path):
    """split '*' spans 3 zarr files; restricted items equal the full items incl. labels."""
    bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    rows = [(c, s + 64, s + 64 * 5 + (i % 3) * 64, "hot") for i, (c, s, e, _) in enumerate(bed.itertuples(index=False))]
    _, _, cm = write_classes(tmp_path, rows, {"bg": 1, "hot": 5})
    full = SeqDataset(str(data_dir), "*", mode="eval", class_map=cm)
    sub = SeqDataset(str(data_dir), "*", mode="eval", class_map=cm)
    assert len(full.zarr_files) == 3 and len(full) == 12
    keep = np.array([11, 0, 5, 7, 4, 8])  # crosses all zarr boundaries, unordered
    sub.restrict(keep)
    sub.restrict([5, 1, 3, 0])  # compose -> keep[[5,1,3,0]]
    comp = keep[[5, 1, 3, 0]]
    for i, k in enumerate(comp):
        a, b = sub[i], full[int(k)]
        assert torch.equal(a.sequence, b.sequence)
        assert torch.equal(a.coverage_targets, b.coverage_targets)
        assert int(a.seq_index) == int(b.seq_index)
        assert torch.equal(a.bin_labels, b.bin_labels)
    # seeded train-mode tuple path too
    subt = SeqDataset(str(data_dir), "*", mode="train", class_map=cm)
    fullt = SeqDataset(str(data_dir), "*", mode="train", class_map=cm)
    subt.restrict(keep)
    for i, k in enumerate(keep):
        a, b = subt[(i, 1, True)], fullt[(int(k), 1, True)]
        assert torch.equal(a.sequence, b.sequence) and torch.equal(a.bin_labels, b.bin_labels)
        assert torch.equal(a.coverage_targets, b.coverage_targets)


def _weights_file(rows, weights, path):
    sw = rows[[0, 1, 2]].copy()
    sw.columns = ["chrom", "start", "end"]
    sw["weight"] = weights
    sw.to_csv(path, sep="\t", index=False)
    return path


@pytest.mark.parametrize("select", ["bed", "chroms"])
def test_class_sample_weights_and_online_hook_match_reduced(tmp_path, data_dir, select):
    """Class table + nonuniform sample weights + GradientAlignmentHook (eta>0) + meta_valid:
    subset run is bit-identical to a physically reduced copy."""
    rows = train_rows(data_dir)  # 4 fold2 rows; chr1 at positions 0, 2
    if select == "bed":
        keep_pos, drop_pos = [0, 2, 3], [1]
        tw = {"bed": str(write_bed(rows.iloc[keep_pos], tmp_path / "keep.bed"))}
    else:
        keep_pos = [i for i in range(4) if rows.iloc[i][0] == "chr1"]
        drop_pos = [i for i in range(4) if i not in keep_pos]
        tw = {"chroms": ["chr1"]}
    hook = hook_spec("baskerville.online_weights:GradientAlignmentHook", eta=0.5, every=1)
    allw = [1.0, 7.0, 3.0, 5.0]
    sw_full = _weights_file(rows, allw, tmp_path / "sw_full.tsv")
    sw_red = _weights_file(rows.iloc[keep_pos], [allw[i] for i in keep_pos], tmp_path / "sw_red.tsv")

    p = params_for(tmp_path, data_dir, hook=hook)
    p["train"]["loss_weights"]["sample_weights"] = str(sw_full)
    p["train"]["train_windows"] = tw
    sub = run(tmp_path, data_dir, "sub", p)

    reduced = drop_train_windows(data_dir, tmp_path / "reduced", drop_pos)
    p2 = params_for(tmp_path, reduced, hook=hook)
    p2["train"]["loss_weights"]["sample_weights"] = str(sw_red)
    ref = run(tmp_path, reduced, "ref", p2)

    assert same(model_state(sub), model_state(ref))
    cs = torch.load(sub / "checkpoint.pth", map_location="cpu")
    cr = torch.load(ref / "checkpoint.pth", map_location="cpu")
    assert torch.equal(cs["class_weights"][0], cr["class_weights"][0])
    # sample weights: kept rows equal (vectors are indexed by sequences.bed row)
    full_bed = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    red_bed = pd.read_csv(reduced / "sequences.bed", sep="\t", header=None)
    for pos in keep_pos:
        r = rows.iloc[pos]
        i_full = int(np.flatnonzero((full_bed[1] == r[1]) & (full_bed[0] == r[0]))[0])
        i_red = int(np.flatnonzero((red_bed[1] == r[1]) & (red_bed[0] == r[0]))[0])
        assert float(cs["sample_weights"][0][i_full]) == float(cr["sample_weights"][0][i_red])
    kept_mean = np.mean([allw[i] for i in keep_pos])
    assert abs(float(cs["sample_weights"][0][int(np.flatnonzero((full_bed[1] == rows.iloc[keep_pos[0]][1]))[0])]) - allw[keep_pos[0]] / kept_mean) < 1e-6
    # validation / early-stop metrics identical too
    ms = pd.read_csv(sub / "metrics.tsv", sep="\t")
    mr = pd.read_csv(ref / "metrics.tsv", sep="\t")
    pd.testing.assert_frame_equal(ms.drop(columns=[c for c in ms if "time" in c]), mr.drop(columns=[c for c in mr if "time" in c]))
    cws = pd.read_csv(sub / "class_weights_ds0.tsv", sep="\t")
    cwr = pd.read_csv(ref / "class_weights_ds0.tsv", sep="\t")
    pd.testing.assert_frame_equal(cws.drop(columns=[c for c in cws if c.startswith("filtered")]), cwr)


def test_edge_cases_bed(tmp_path, data_dir, capsys):
    ds = SeqDataset(str(data_dir), "train", fold=0)
    rows = ds.seqs_bed.iloc[ds.seq_indexes]
    # duplicates + extra columns + a valid-fold row + an unknown row
    other = pd.read_csv(data_dir / "sequences.bed", sep="\t", header=None)
    val = other[other[3] == "fold1"].iloc[[0]]
    t = pd.concat([rows.iloc[[0, 0, 2]][["chrom", "start", "end"]].assign(x="n"),
                   pd.DataFrame({"chrom": [val.iloc[0][0], "chr9"], "start": [val.iloc[0][1], 5], "end": [val.iloc[0][2], 9], "x": ["v", "u"]})])
    bed = tmp_path / "dup.bed"
    t.to_csv(bed, sep="\t", header=False, index=False)
    keep = hound_train.select_rows(ds, {"bed": str(bed)})
    # direct select_rows (strict=False): dups collapse; rows matching no training window are
    # ignored with a warning (train_windows itself is strict by default and raises)
    assert keep.tolist() == [0, 2]
    assert "2 rows of bed" in capsys.readouterr().out
    # chrom-name mismatch in exclude_bed: excludes nothing, with a warning (strict mode raises)
    mis = rows.iloc[[1]][["chrom", "start", "end"]].copy()
    mis["chrom"] = mis["chrom"].str.removeprefix("chr")
    mb = tmp_path / "mis.bed"
    mis.to_csv(mb, sep="\t", header=False, index=False)
    assert hound_train.select_rows(ds, {"exclude_bed": str(mb)}).tolist() == [0, 1, 2, 3]
    assert "match no window" in capsys.readouterr().out
    # intersection of chroms and bed
    assert hound_train.select_rows(ds, {"bed": str(bed), "chroms": ["chr2"]}).tolist() == [
        i for i in [0, 2] if rows.iloc[i].chrom == "chr2"]
