"""eQTL soft-sign steering (eqtl_steer.EqtlSoftSign) and WindowAlignmentHook's "eqtl" part."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from baskerville import dataset
from baskerville.dataset import SeqDataset
from baskerville.eqtl_steer import BASE, EqtlSoftSign, readout_untransform
from tests.test_online_weights import ONES, hook_spec, params_for, run
from tests.test_output_loss_weights import make_data, model_state, same

TT = {"t1": [0, 1], "t2": [2]}
INV = "ACGT"


@pytest.fixture
def data_dir(tmp_path):
    return make_data(tmp_path / "data")


def stored_base(data_dir, chrom, pos):
    """Stored base (index) at 1-based pos in the validation window holding it (fold1 for --fold 0)."""
    ds = SeqDataset(str(data_dir), "valid", fold=0)
    rows = ds.seqs_bed.iloc[ds.seq_indexes].reset_index(drop=True)
    i = int(np.flatnonzero((rows.chrom == chrom) & (rows.start <= pos - 1) & (rows.end > pos - 1))[0])
    x = ds[i].sequence
    return int(np.flatnonzero(x[:, pos - 1 - int(rows.start[i])].numpy())[0])


def steer_inputs(tmp_path, data_dir):
    """Genes and variants in validation windows chr1:70000-72048 and chr2:60000-62048."""
    genes = pd.DataFrame([
        ("chr1", 70600, 70700, "G1.1", ".", "+"), ("chr1", 71000, 71100, "G1.1", ".", "+"),
        ("chr2", 60300, 60501, "G2.3", ".", "-"), ("chr2", 60100, 60200, "G2.3", ".", "-"),
    ])
    gb = tmp_path / "genes.bed"
    genes.to_csv(gb, sep="\t", header=False, index=False)
    rows = []

    def var(chrom, pos, kind, gene, tissue, afc, pip=0.9):
        b = stored_base(data_dir, chrom, pos)
        other = (b + 1) % 4
        if kind == "ref":  # stored base is REF
            ref, alt = INV[b], INV[other]
        elif kind == "alt":  # stored base is ALT
            ref, alt = INV[other], INV[b]
        else:  # neither allele stored
            ref, alt = INV[(b + 1) % 4], INV[(b + 2) % 4]
        rows.append((f"{chrom}_{pos}_{ref}_{alt}_b38", chrom, pos, gene, tissue, 0, afc, pip, 1))

    var("chr1", 70800, "ref", "G1", "T1", 0.8)
    var("chr1", 70800, "ref", "G1", "T2", 0.4)
    var("chr1", 70900, "alt", "G1", "T1", -0.6)
    var("chr1", 70950, "mismatch", "G1", "T1", 0.3)
    var("chr1", 71200, "ref", "G1", "T1", 0.5)
    var("chr1", 71200, "ref", "G1", "T2", -0.5)  # discordant -> dropped
    var("chr2", 60700, "ref", "G2", "T2", 0.7, pip=0.6)
    var("chr2", 60800, "ref", "G2", "T1", 0.2, pip=0.3)  # PIP < 0.5 -> dropped
    vb = tmp_path / "variants.tsv"
    pd.DataFrame(rows, columns=["snp", "chrom", "pos", "gene", "tissue", "tssd", "afc", "pip", "label"]).to_csv(
        vb, sep="\t", index=False)
    return vb, gb


def steer(tmp_path, data_dir, **kw):
    vb, gb = steer_inputs(tmp_path, data_dir)
    ds = SeqDataset(str(data_dir), "valid", fold=0)
    args = dict(chroms=("chr1", "chr2"), min_context_bp=256, tissue_tracks=TT, pairs_per_refresh=2)
    args.update(kw)
    return EqtlSoftSign(ds, vb, gb, **args)


def test_readout_untransform_matches_the_scorer():
    df = pd.DataFrame({"clip_soft": [5.0, 5.0, np.nan, 5.0], "sum_stat": ["sum_sqrt", "sum", "sum_sqrt", "sum_exp75"],
                       "scale": [30.0, 2.0, 1.0, 3.0]})
    y = torch.rand(4, 50) * 9
    ref = dataset.untransform_preds(y.clone(), df, unscale=False)
    cs = torch.tensor(df.clip_soft.fillna(np.inf).to_numpy(), dtype=torch.float32)
    sq = torch.tensor(df.sum_stat.str.contains("_sqrt").to_numpy())
    e75 = torch.tensor(df.sum_stat.str.contains("_exp75").to_numpy())
    out = readout_untransform(y, cs, sq, e75)
    assert torch.allclose(out, ref.float(), rtol=1e-5)
    yg = y.clone().requires_grad_(True)
    readout_untransform(yg, cs, sq, e75).sum().backward()
    assert torch.isfinite(yg.grad).all()


def test_pairs_windows_alleles_and_filters(tmp_path, data_dir):
    s = steer(tmp_path, data_dir)
    c = s.counts
    assert c["allele_mismatch"] == 1 and c["stored_base_is_alt"] == 1 and c["discordant_pairs"] == 1
    assert c["units"] == 3 and c["pairs"] == 3  # chr1 70800 (2 tissues), chr1 70900, chr2 60700
    by_off = {(u.window, u.offset): u for u in s.units}
    ds = SeqDataset(str(data_dir), "valid", fold=0)
    rows = ds.seqs_bed.iloc[ds.seq_indexes].reset_index(drop=True)
    w1 = int(np.flatnonzero((rows.chrom == "chr1") & (rows.start == 70000))[0])
    u = by_off[(w1, 799)]
    assert u.stored_is_ref and len(u.pairs) == 1 and len(u.pairs[0].tissues) == 2
    p = u.pairs[0]
    assert math.isclose(p.afc, 0.6) and math.isclose(p.pip, 0.9) and math.isclose(p.weight, 0.54)
    # exons 70600-70700 and 71000-71100 -> bins 18..21 and 31..34 (32 bp bins from 70000), inside the central part
    assert p.bins.tolist() == list(range(18, 22)) + list(range(31, 35))
    assert not by_off[(w1, 899)].stored_is_ref
    # stored base is ALT, so the substituted base is REF = (stored + 1) % 4
    assert by_off[(w1, 899)].other == (stored_base(data_dir, "chr1", 70900) + 1) % 4


class CompareEqtl:
    """At step 1: EqtlSoftSign scores vs an independent scorer-style reference (batch-1 forwards,
    dataset.untransform_preds), and the accumulated gradient vs one-graph autograd."""

    result = None
    paths = None

    def before_step(self, trainer, batch, di):
        if trainer._step != 1:
            return
        vb, gb = CompareEqtl.paths
        # exercise the untransform: sqrt tracks with a soft clip low enough to bind
        md = trainer.meta_data
        md.targets_df = md.targets_df.assign(sum_stat=["sum_sqrt", "sum_sqrt", "sum", "sum_exp75"], clip_soft=0.5)
        s = EqtlSoftSign(trainer.meta_data, vb, gb, chroms=("chr1", "chr2"), min_context_bp=256, tissue_tracks=TT,
                         pairs_per_refresh=100)
        targets = trainer.meta_data.targets_df
        # reference scores
        ref_scores, got = [], []
        for u in s.units:
            x = s._sequence(u.window).float()
            xs = x.clone()
            xs[:, u.offset] = 0
            xs[u.other, u.offset] = 1
            xr, xa = (x, xs) if u.stored_is_ref else (xs, x)
            yr = trainer.forward_eval(xr[None])[0].detach()
            ya = trainer.forward_eval(xa[None])[0].detach()
            for p in u.pairs:
                t_scores = []
                for ti in p.tissues:
                    a = dataset.untransform_preds(ya[ti][:, p.bins].clone(), targets.iloc[ti]).double().sum(1)
                    b = dataset.untransform_preds(yr[ti][:, p.bins].clone(), targets.iloc[ti]).double().sum(1)
                    t_scores.append(float(torch.mean(torch.log2(a + 1) - torch.log2(b + 1))))
                ref_scores.append(np.mean(t_scores))
            with torch.no_grad():
                got += s.unit_scores(u, s._predict(trainer, s._inputs(u, trainer.device), False)).tolist()
        # gradient: accumulated vs one graph with the same fixed scale
        params = trainer.trainable_params()
        s.scale = 0.37
        for p in params:
            p.grad = None
        state = s.state_dict()
        loss_acc, _ = s.backward(trainer)
        g_acc = [None if p.grad is None else p.grad.detach().clone() for p in params]
        for p in params:
            p.grad = None
        s.load_state_dict(state)
        units = s.sample()
        w_total = sum(p.weight for u in units for p in u.pairs)
        total = 0
        with trainer.eval_mode():  # the reference backward also recomputes checkpointed blocks in eval mode
            for u in units:
                sc = s.unit_scores(u, s._predict(trainer, s._inputs(u, trainer.device), True))
                sign = torch.tensor([math.copysign(1.0, p.afc) for p in u.pairs], dtype=sc.dtype)
                w = torch.tensor([p.weight for p in u.pairs], dtype=sc.dtype)
                total = total + (w * torch.nn.functional.softplus(-(sc / 0.37) * sign)).sum() / w_total
            g_one = torch.autograd.grad(total, params, allow_unused=True)
        for p in params:
            p.grad = None
        CompareEqtl.result = (np.array(got), np.array(ref_scores), loss_acc, float(total), g_acc, g_one)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_scores_match_reference_and_gradient_accumulates(tmp_path, data_dir, checkpoint):
    """With gradient-checkpointed blocks holding dropout and BatchNorm, the backward must recompute
    them in eval mode too (a train-mode recompute would change the gradient)."""
    CompareEqtl.paths = steer_inputs(tmp_path, data_dir)
    CompareEqtl.result = None
    p = params_for(tmp_path, data_dir, table=ONES, hook=hook_spec(f"{__name__}:CompareEqtl"), epochs=1, dropout=0.3)
    if checkpoint:
        p["model"]["trunk"][0].update({"dropout": 0.3, "grad_checkpoint": True})
        p["model"]["trunk"][1]["grad_checkpoint"] = True
    run(tmp_path, data_dir, f"cmp{int(checkpoint)}", p)
    got, ref, la, lo, ga, go = CompareEqtl.result
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-6)
    assert math.isclose(la, lo, rel_tol=1e-5)
    for a, b in zip(ga, go):
        if a is None or b is None:
            assert (a is None or float(a.abs().max()) == 0) and (b is None or float(b.abs().max()) == 0)
        else:
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-7)


def eqtl_hook(tmp_path, data_dir, **kw):
    vb, gb = steer_inputs(tmp_path, data_dir)
    args = dict(steer={"coverage": 0.5, "eqtl": 0.5}, refresh_every=100, direction_batches=1,
                eqtl={"variants": str(vb), "genes_bed": str(gb), "chroms": ["chr1", "chr2"], "min_context_bp": 256,
                      "tissue_tracks": TT, "pairs_per_refresh": 2})
    args.update(kw)
    return hook_spec("baskerville.online_weights:WindowAlignmentHook", **args)


def test_eqtl_steering_eta_zero_is_bit_identical_and_logs(tmp_path, data_dir):
    static = run(tmp_path, data_dir, "static", params_for(tmp_path, data_dir, table=ONES, dropout=0.3))
    out = run(tmp_path, data_dir, "eq0", params_for(tmp_path, data_dir, table=ONES, dropout=0.3,
                                                    hook=eqtl_hook(tmp_path, data_dir, eta=0.0)))
    assert same(model_state(static), model_state(out))
    steer_log = pd.read_csv(out / "window_steer.tsv", sep="\t")
    for col in ("L_coverage", "L_eqtl", "g_eqtl_norm", "cos_coverage_eqtl", "eqtl_sign_agree", "eqtl_spearman"):
        assert col in steer_log
    assert (steer_log.L_eqtl > 0).all() and (steer_log.usable_parts == "coverage,eqtl").all()
    assert (pd.read_csv(out / "window_eqtl_pairs.tsv", sep="\t").pairs == 3).all()


def test_eqtl_steering_resume_is_identical(tmp_path, data_dir):
    full = run(tmp_path, data_dir, "full", params_for(tmp_path, data_dir, table=ONES, epochs=3,
                                                      hook=eqtl_hook(tmp_path, data_dir, eta=0.5)))
    run(tmp_path, data_dir, "res", params_for(tmp_path, data_dir, table=ONES, epochs=1,
                                              hook=eqtl_hook(tmp_path, data_dir, eta=0.5)))
    res = run(tmp_path, data_dir, "res", params_for(tmp_path, data_dir, table=ONES, epochs=3,
                                                    hook=eqtl_hook(tmp_path, data_dir, eta=0.5)))
    a = torch.load(full / "checkpoint.pth", map_location="cpu")
    b = torch.load(res / "checkpoint.pth", map_location="cpu")
    assert same(a["model"], b["model"])
    assert torch.equal(a["sample_weights"][0], b["sample_weights"][0])
    assert a["hook_state"] == b["hook_state"] and a["hook_state"]["eqtl"]["scale"] is not None
    la = pd.read_csv(full / "window_steer.tsv", sep="\t")
    lb = pd.read_csv(res / "window_steer.tsv", sep="\t")
    pd.testing.assert_frame_equal(la.drop(columns=["seconds"]), lb.drop(columns=["seconds"]))


def test_sampler_cycles_through_units(tmp_path, data_dir):
    s = steer(tmp_path, data_dir, pairs_per_refresh=1)
    seen = [id(s.sample()[0]) for _ in range(6)]
    assert len(set(seen[:3])) == 3 and set(seen[:3]) == set(seen[3:])  # one pass covers every unit once
    with pytest.raises(ValueError, match="no scorable pairs"):
        steer(tmp_path, data_dir, chroms=("chr9",))


def test_missing_steering_part_is_reported(tmp_path, data_dir, monkeypatch):
    from baskerville import online_weights

    orig = online_weights.WindowAlignmentHook.part_gradient

    def part_gradient(self, trainer, part, step):
        if part == "eqtl":
            return None, 0.0, 0.0, []
        return orig(self, trainer, part, step)

    monkeypatch.setattr(online_weights.WindowAlignmentHook, "part_gradient", part_gradient)
    with pytest.warns(UserWarning, match="gave no usable gradient"):
        out = run(tmp_path, data_dir, "miss", params_for(tmp_path, data_dir, table=ONES, epochs=1,
                                                          hook=eqtl_hook(tmp_path, data_dir, eta=0.1)))
    log = pd.read_csv(out / "window_steer.tsv", sep="\t")
    assert (log.missing_parts == "eqtl").all() and (log.usable_parts == "coverage").all()
