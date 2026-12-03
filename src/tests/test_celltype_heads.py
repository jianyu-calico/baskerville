"""Cell-type-group output heads (blocks.FinalGrouped) and the shared two-layer control (blocks.FinalMLP)."""

import json

import pytest
import torch

from baskerville import blocks, seqnn
from baskerville.scripts import hound_train
from tests.test_output_loss_weights import make_data, model_state, same, tiny_params

GROUPS = ["b", "a", "b", "c", "a", "a"]  # 6 targets, 3 groups, interleaved


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_shapes_and_registration():
    x = torch.randn(2, 8, 16)
    for head in (blocks.FinalGrouped(8, 6, GROUPS, hidden=4), blocks.FinalMLP(8, 6, hidden=5)):
        y = head(x)
        assert y.shape == (2, 6, 16) and (y > 0).all()  # softplus
    assert blocks.name_module["FinalGrouped"] is blocks.FinalGrouped
    assert blocks.name_module["FinalMLP"] is blocks.FinalMLP
    with pytest.raises(ValueError, match="group labels"):
        blocks.FinalGrouped(8, 5, GROUPS)


def test_tracks_route_to_their_group_and_order_is_restored():
    torch.manual_seed(0)
    head = blocks.FinalGrouped(8, 6, GROUPS, hidden=4, output_act="linear").eval()
    assert head.group_names == ["b", "a", "c"] and head.group_sizes == [2, 3, 1]
    x = torch.randn(2, 8, 16)
    base = head(x).detach()
    # perturb one group's second layer: only that group's targets change
    for gi, name in enumerate(head.group_names):
        h2 = blocks.FinalGrouped(8, 6, GROUPS, hidden=4, output_act="linear").eval()
        h2.load_state_dict(head.state_dict())
        with torch.no_grad():
            h2.out[gi].bias += 1.0
        diff = (h2(x) - base).abs().amax(dim=(0, 2))
        assert torch.equal(diff > 1e-6, torch.tensor([g == name for g in GROUPS]))
    # reassembly: biases set to distinct values per output slot land on the right targets
    with torch.no_grad():
        for conv in head.out:
            conv.weight.zero_()
        slot = 0
        target_of_slot = [t for n in head.group_names for t, g in enumerate(GROUPS) if g == n]
        for conv in head.out:
            for k in range(conv.out_channels):
                conv.bias[k] = 100 + target_of_slot[slot]
                slot += 1
    y = head(x)
    for t in range(6):
        assert torch.allclose(y[:, t], torch.full_like(y[:, t], 100.0 + t))


def test_parameter_counts():
    d, T, h = 384, 768, 64
    sizes = [30] * 25 + [18]  # 26 groups, 768 targets
    groups = [g for g, n in enumerate(sizes) for _ in range(n)]
    norm = 2 * d  # BatchNorm affine
    final = blocks.Final(d, T)
    grouped = blocks.FinalGrouped(d, T, groups, hidden=h)
    assert n_params(final) == norm + d * T + T
    assert n_params(grouped) == norm + len(sizes) * (d * h + h) + h * T + T
    hb = round((n_params(grouped) - norm - T) / (d + 1 + T))  # match the total
    mlp = blocks.FinalMLP(d, T, hidden=hb)
    assert n_params(mlp) == norm + d * hb + hb + hb * T + T
    assert abs(n_params(mlp) - n_params(grouped)) <= d + 1 + T


def test_initial_output_scale_close_to_final():
    torch.manual_seed(0)
    x = torch.randn(4, 64, 256)
    groups = [i % 5 for i in range(40)]
    sd = {}
    for name, head in (("final", blocks.Final(64, 40, act_func="silu")),
                       ("grouped", blocks.FinalGrouped(64, 40, groups, hidden=16, act_func="silu")),
                       ("mlp", blocks.FinalMLP(64, 40, hidden=80, act_func="silu"))):
        torch.manual_seed(1)
        head.train()
        z = head.conv(head.act(head.norm(x))) if name == "final" else None
        if name != "final":
            head.output_act = torch.nn.Identity()
            z = head(x)
        sd[name] = float(z.std())
    for name in ("grouped", "mlp"):
        assert 0.3 < sd[name] / sd["final"] < 3, sd


def tiny_model_params(head):
    p = tiny_params(1)
    p["model"]["head_human"] = head
    return p


def test_seqnn_builds_heads_and_output_depth():
    for head in ({"name": "FinalGrouped", "in_channels": 16, "num_targets": 4, "groups": [0, 0, 1, 2], "hidden": 3},
                 {"name": "FinalMLP", "in_channels": 16, "num_targets": 4, "hidden": 7}):
        m = seqnn.SeqNN(tiny_model_params(head)["model"])
        assert m.output_depth() == 4
        y = m.model(torch.rand(1, 4, 2048)).coverage
        assert y.shape[1] == 4


def run(tmp_path, data_dir, name, head):
    p = tiny_model_params(head)
    p["train"]["train_epochs_max"] = 2
    p["train"]["seed"] = 1
    pf = tmp_path / f"{name}.json"
    pf.write_text(json.dumps(p))
    out = tmp_path / name
    hound_train.main(["-o", str(out), "--fold", "0", str(pf), str(data_dir)])
    return out


def test_training_runs_and_final_is_unchanged(tmp_path):
    data_dir = make_data(tmp_path / "data")
    final = {"name": "Final", "in_channels": 16, "num_targets": 4}
    a = run(tmp_path, data_dir, "final_a", final)
    b = run(tmp_path, data_dir, "final_b", final)
    assert same(model_state(a), model_state(b))  # the plain head is deterministic
    g = run(tmp_path, data_dir, "grouped",
            {"name": "FinalGrouped", "in_channels": 16, "num_targets": 4, "groups": [0, 0, 1, 2], "hidden": 3})
    s = model_state(g)
    assert any("out.2" in k for k in s) and all(torch.isfinite(v).all() for v in s.values() if v.is_floating_point())
