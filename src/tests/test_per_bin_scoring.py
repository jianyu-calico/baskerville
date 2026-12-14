"""Offline per-bin scoring (baskerville.per_bin_scoring, scripts/hound_score_bins):
scores sum to g . v, finite difference = autograd JVP, eval-mode determinism and exact
parameter restore, projection removes u, disjoint validation halves, aggregates, and the
CLI end to end on toy data (valid fold for directions, train folds for scores, test
fold never opened; resume skips finished parts)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.func import functional_call, jvp

from baskerville import metrics, per_bin_scoring as PB, region_steering as RS
from baskerville.dataset import SeqDataset
from baskerville.scripts import hound_score_bins as HS
from baskerville.seqnn import SeqNN
from tests import lightning_helpers as H
from tests.test_output_loss_weights import BINS
from tests.test_region_steering import class_bed, e022_params, steer_data

# float64 central differences need eps below the toy model's max-pool kinks (an argmax
# switch inside +-eps biases the difference; measured: rel. error 4e-3 at eps_rel 1e-5,
# 2e-10 at 1e-6)
EPS64 = 1e-7
TREE = dict(split_step=0.09, split_knee=2, weight_range=10, weight_exp=8)


def toy(seed=0, T=5, B=2):
    torch.manual_seed(seed)
    p = H.params()["model"]
    p["head_human"]["num_targets"] = T
    model = SeqNN(p).model.double().eval()
    x = torch.nn.functional.one_hot(torch.randint(0, 4, (B, p["seq_length"])), 4)
    x = x.permute(0, 2, 1).double()
    y = torch.rand(B, T, BINS, dtype=torch.float64) * 3
    return model, x, y


def tree_none():
    fn = metrics.PoissonTreeLoss(**TREE)
    fn.reduction = "none"
    return fn


def rand_dir(fp, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(sum(fp.sizes), generator=g, dtype=torch.float64)


def test_scores_sum_to_g_dot_v():
    model, x, y = toy()
    fp = PB.FlatParams(RS.trunk_parameters(model))
    mf = lambda xx: model(xx, 0).coverage  # noqa: E731
    theta0 = fp.flat()
    dirs = {"a": rand_dir(fp, 1), "b": rand_dir(fp, 2)}
    loss_fn = tree_none()
    scores, per_track = PB.window_scores(mf, fp, theta0, x, y, loss_fn, None, dirs, EPS64)
    chk = PB.check_sum(fp, x, y, loss_fn, None, dirs, scores, mf)
    for k in dirs:
        assert chk[k]["rel_diff"] < 1e-6, chk[k]
    assert per_track.shape == (2, 5)
    # each window's scores only depend on that window (eval mode, per-window loss)
    one, _ = PB.window_scores(mf, fp, theta0, x[:1], y[:1], loss_fn, None, dirs, EPS64)
    assert torch.allclose(one["a"][0], scores["a"][0], rtol=1e-6, atol=1e-12)


def test_finite_difference_matches_autograd_jvp():
    model, x, _ = toy()
    names = [n for n, p in model.named_parameters() if n.startswith("trunk.")]
    params = dict(model.named_parameters())
    fp = PB.FlatParams([params[n] for n in names])
    v = rand_dir(fp)
    theta0 = fp.flat()
    tangents = dict(zip(names, fp.chunks(v)))
    primals = {n: params[n].detach() for n in names}

    def f(trunk):
        return functional_call(model, {**dict(model.named_parameters()), **trunk}, (x, 0)).coverage

    _, exact = jvp(f, (primals,), (tangents,))
    fd = PB.fd_jvp(lambda: model(x, 0).coverage, fp, theta0, v, PB.eps_for(theta0, v, EPS64))
    rel = (fd - exact).norm() / exact.norm()
    assert rel < 1e-6, rel
    fwd = PB.fwd_jvp(model, names, fp, x, v)  # the scorer's forward-mode path
    assert torch.allclose(fwd, exact, rtol=1e-10, atol=1e-12)


def test_eval_mode_is_deterministic_and_parameters_restored():
    model, x, y = toy()
    model.float()
    x = x.float()
    fp = PB.FlatParams(RS.trunk_parameters(model))
    buffers = {k: b.clone() for k, b in model.named_buffers()}
    theta0 = fp.flat()
    mf = lambda xx: model(xx, 0).coverage  # noqa: E731
    with torch.no_grad():
        assert torch.equal(mf(x), mf(x))
    PB.window_scores(mf, fp, theta0, x, y.float(), tree_none(), None,
                     {"a": rand_dir(fp).float()}, 1e-3)
    assert torch.equal(fp.flat(), theta0)  # bit-exact restore
    for k, b in model.named_buffers():
        assert torch.equal(b, buffers[k]), k  # BatchNorm statistics untouched


def test_projection_removes_u():
    g = torch.Generator().manual_seed(0)
    u, v = torch.randn(1000, generator=g), torch.randn(1000, generator=g)
    w = PB.project_out(v + 3 * u, u)
    assert abs(float(w @ u)) < 1e-4 * float(u.norm() * w.norm())
    raw = {"u": u, "qmap": v + 3 * u, "deviation": v - u}
    out = PB.project_directions(raw, ["qmap", "deviation"])
    for k in ("qmap", "deviation"):
        assert abs(RS.cosine(out[k], u)) < 1e-5
    assert torch.equal(out["u"], u)


def test_split_halves_are_disjoint_whole_clusters():
    # three overlap clusters on chr1 (stride 25 < width 100), one on chr2
    chrom = np.array(["chr1"] * 9 + ["chr2"] * 3)
    start = np.array([0, 25, 50, 1000, 1025, 2000, 2025, 2050, 2075, 0, 25, 50])
    end = start + 100
    a, b = PB.split_halves(chrom, start, end)
    assert sorted(np.concatenate([a, b]).tolist()) == list(range(12))
    cid = PB.window_clusters(chrom, start, end)
    assert len(np.unique(cid)) == 4
    assert not set(cid[a]) & set(cid[b])  # whole clusters only
    assert abs(len(a) - len(b)) <= 2
    with pytest.raises(ValueError):
        PB.check_disjoint(chrom, start, end, np.array([0]), np.array([1]))
    # adjacent (touching, no shared base) windows may sit in different halves
    PB.check_disjoint(np.array(["c", "c"]), np.array([0, 100]), np.array([100, 200]),
                      np.array([0]), np.array([1]))


def test_aggregates_and_bf16_bits():
    g = torch.Generator().manual_seed(0)
    B, T, L = 2, 3, 16
    s = {k: torch.randn(B, T, L, generator=g) for k in ("q_A", "q_B")}
    labels = torch.randint(0, 4, (B, L), generator=g)
    out = PB.aggregate(s, labels, 4, [("q", "q_A", "q_B")])
    s128 = PB.from_bf16_bits(out["s128_q_A"])
    exact = PB.sum_bins(s["q_A"], 4).numpy()
    assert s128.shape == (B, T, L // 4)
    assert np.allclose(s128, exact, rtol=2 ** -8, atol=1e-6)
    assert np.allclose(out["wt_q_A"], s["q_A"].double().sum(-1).numpy())
    assert np.allclose(out["class_q_A"].sum(1), out["wt_q_A"], atol=1e-5)
    m = out["mom32_q"]
    a, b = s["q_A"].double(), s["q_B"].double()
    assert np.allclose(m[..., 4], (a * b).sum(-1).numpy())
    assert np.allclose(m[..., 2], (a * a).sum(-1).numpy())
    assert out["mom128_q"].shape == (B, T, 5)


# -- CLI end to end -------------------------------------------------------------------


def cli_setup(tmp_path):
    data = steer_data(tmp_path / "d")
    p = e022_params(tmp_path, data, weights=False)
    pf = H.write_params(tmp_path, p, "params")
    steer = {"train": {"region_steering": {
        "rna_groups": ["ra", "rb"],
        "deviation": {"threshold": [0.5, 0.5], "pseudocount": [0.1, 0.1],
                      "denominators": [1.0, 1.0], "block_bins": 4,
                      "unit_classes": ["gene_var", "gene_const"]}}}}
    sf = tmp_path / "steer.json"
    sf.write_text(json.dumps(steer))
    torch.manual_seed(0)
    nn = SeqNN(dict(p["model"]))
    mfile = tmp_path / "model.pth"
    torch.save(nn.model.state_dict(), mfile)
    bed = class_bed(tmp_path, data)
    return data, pf, sf, mfile, bed


def test_cli_directions_score_fdcheck(tmp_path, monkeypatch):
    data, pf, sf, mfile, bed = cli_setup(tmp_path)
    opened = []
    orig = SeqDataset.__getitem__

    def spy(self, idx):
        opened.append(tuple(self.zarr_files))
        return orig(self, idx)

    monkeypatch.setattr(SeqDataset, "__getitem__", spy)
    com = [str(pf), str(mfile), str(data), "--fold", "0", "--steer_params", str(sf),
           "--bin_classes", str(bed), "--device", "cpu", "--batch_size", "2"]
    d = tmp_path / "dirs"
    HS.main(["directions", *com, "-o", str(d)])
    meta = json.loads((d / "meta.json").read_text())
    halves = pd.read_csv(d / "halves.tsv", sep="\t")
    assert set(halves.half) == {"A", "B"} and halves["index"].is_unique
    dirs = torch.load(d / "directions.pt", weights_only=False)
    for t in HS.TARGETS:
        for h in "AB":
            v, u = dirs["projected"][(t, h)], dirs["raw"][("u", h)]
            assert abs(RS.cosine(v, u)) < 1e-4
            assert v.norm() > 0
    assert meta["halves"]["A"]["windows"] + meta["halves"]["B"]["windows"] == len(halves)
    dir_reads = {z for zs in opened for z in zs}
    assert all(z.endswith("fold1.zarr") for z in dir_reads), dir_reads

    opened.clear()
    s = tmp_path / "scores"
    HS.main(["score", *com, "-o", str(s), "--directions", str(d / "directions.pt"),
             "--part_size", "3", "--eps_rel", "1e-3"])
    reads = {z for zs in opened for z in zs}
    assert not any(z.endswith("fold0.zarr") for z in reads)
    assert not any(z.endswith("fold1.zarr") for z in reads)
    win = pd.read_csv(s / "windows.tsv", sep="\t")
    parts = sorted(s.glob("part_*"))
    assert len(parts) == -(-len(win) // 3) and all((q / "DONE").exists() for q in parts)
    agg = np.load(parts[0] / "aggregates.npz")
    pm = json.loads((parts[0] / "meta.json").read_text())
    names = [f"{t}_{h}" for t in HS.TARGETS for h in "AB"]
    assert sorted(pm["directions"]) == sorted(names)
    # plumbing only: float32 + max-pool kinks make the toy's finite difference rough
    # (precision is tested in float64 above; on real data fdcheck measures it)
    rel = [c["rel_diff"] for c in pm["sum_check"].values()]
    assert all(np.isfinite(rel)) and max(rel) < 0.5
    s128 = np.load(parts[0] / f"s128_{names[0]}.npy")
    assert s128.dtype == np.uint16 and s128.shape == (3, 8, BINS // 4)
    assert agg[f"wt_{names[0]}"].shape == (3, 8)
    assert agg[f"class_{names[0]}"].shape == (3, 7, 8)
    assert agg["loss_track"].shape == (3, 8)
    wt = agg[f"wt_{names[0]}"]
    assert np.allclose(PB.from_bf16_bits(s128).sum(-1), wt, rtol=2e-2,
                       atol=1e-2 * np.abs(wt).max())

    # resume: finished parts are skipped, an unfinished one is redone
    (parts[-1] / "DONE").unlink()
    before = (parts[0] / "aggregates.npz").stat().st_mtime_ns
    HS.main(["score", *com, "-o", str(s), "--directions", str(d / "directions.pt"),
             "--part_size", "3"])
    assert (parts[0] / "aggregates.npz").stat().st_mtime_ns == before
    assert (parts[-1] / "DONE").exists()

    f = tmp_path / "fd"
    HS.main(["fdcheck", *com, "-o", str(f), "--directions", str(d / "directions.pt"),
             "--n_windows", "1", "--eps_rel", "1e-3,1e-2", "--try_fwd"])
    fd = pd.read_csv(f / "fdcheck.tsv", sep="\t")
    assert (fd.determinism_max_abs.dropna() == 0).all()
    assert np.isfinite(fd.corr128_vs_ref.dropna()).all()
    fwd = fd[(fd.eps_rel.astype(str) == "fwd") & fd.rel_diff.notna()]
    assert len(fwd) == 4 and fwd.rel_diff.max() < 1e-4  # exact JVP: sum_i s_i = g . v
    # forward-mode scoring through the CLI agrees with g . v as well
    s2 = tmp_path / "scores_fwd"
    HS.main(["score", *com, "-o", str(s2), "--directions", str(d / "directions.pt"),
             "--part_size", "3", "--jvp", "fwd", "--parts", "0:1"])
    pm2 = json.loads((s2 / "part_0000" / "meta.json").read_text())
    assert pm2["jvp"] == "fwd"
    assert max(c["rel_diff"] for c in pm2["sum_check"].values()) < 1e-4


def test_null_direction_and_shuffled_groups(tmp_path):
    u = torch.randn(500)
    a = PB.null_direction(500, 1, 3.0, u)
    b = PB.null_direction(500, 1, 3.0, u)
    c = PB.null_direction(500, 2, 3.0, u)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert abs(float(a.norm()) - 3.0) < 1e-4 and abs(RS.cosine(a, u)) < 1e-5
    df = pd.DataFrame({"identifier": list("abcdefgh"), "assay": ["rna"] * 6 + ["dnase", "rna"],
                       "group": ["g1", "g1", "g2", "g2", "g3", "g3", "d", "other"]})
    sp = np.array([1, 0, 2, 3, 4, 5, 6, 7])  # tracks 0, 1 = a strand pair
    out = PB.shuffled_groups(df, "rna", ["g1", "g2", "g3"], sp, seed=0)
    assert out.group[0] == out.group[1]  # the pair moves together
    reps = [0, 2, 3, 4, 5]  # one entry per sample (the pair counts once)
    assert sorted(out.group[reps]) == sorted(df.group[reps])  # group sizes in samples kept
    assert list(out.group[6:]) == ["d", "other"]  # other tracks untouched
    assert any(PB.shuffled_groups(df, "rna", ["g1", "g2", "g3"], sp, seed=k).group[:6].tolist()
               != df.group[:6].tolist() for k in range(5))


def test_cli_nulls_and_scoring(tmp_path):
    data, pf, sf, mfile, bed = cli_setup(tmp_path)
    com = [str(pf), str(mfile), str(data), "--fold", "0", "--steer_params", str(sf),
           "--bin_classes", str(bed), "--device", "cpu", "--batch_size", "2"]
    d = tmp_path / "dirs"
    HS.main(["directions", *com, "-o", str(d)])
    n = tmp_path / "nulls"
    HS.main(["nulls", *com, "-o", str(n), "--directions", str(d / "directions.pt")])
    nd = torch.load(n / "nulls.pt", weights_only=False)
    assert sorted(k[0] for k in nd["projected"]) == ["null1", "null2", "permdev"]
    s = tmp_path / "scores"
    HS.main(["score", *com, "-o", str(s), "--directions", str(n / "nulls.pt"), "--part_size", "4"])
    agg = np.load(sorted(s.glob("part_*"))[0] / "aggregates.npz")
    assert "wt_null1_A" in agg and "wt_permdev_A" in agg and not any(k.startswith("mom") for k in agg)


def test_write_part_needs_no_rename(tmp_path, monkeypatch):
    def no_rename(*a, **k):
        raise OSError(24, "gcsfuse cannot rename directories")

    monkeypatch.setattr(PB.os, "rename", no_rename)
    d = str(tmp_path / "part_0000")
    arrays = {"s128_q_A": np.zeros((2, 3, 4), np.uint16), "wt_q_A": np.ones((2, 3))}
    PB.write_part(d, arrays, {"part": 0})
    assert (tmp_path / "part_0000" / "DONE").exists()
    PB.write_part(d, {**arrays, "wt_q_A": np.full((2, 3), 2.0)}, {"part": 0})  # redo in place
    assert np.load(tmp_path / "part_0000" / "aggregates.npz")["wt_q_A"][0, 0] == 2.0


def test_cli_refuses_weighted_params(tmp_path):
    data, pf, sf, mfile, bed = cli_setup(tmp_path)
    p = json.loads(pf.read_text())
    p["train"]["loss_weights"] = {"bin_classes": str(bed)}
    pf.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="unweighted"):
        HS.main(["directions", str(pf), str(mfile), str(data), "--steer_params", str(sf),
                 "--bin_classes", str(bed), "--device", "cpu", "-o", str(tmp_path / "x")])
