"""Unit tests and fp64 mathematical parity checks for B200 Cerberus optimizations (C4 & C6)."""

import copy
import pytest
import torch
from torch import nn

from baskerville import blocks, seqnn
from baskerville.lightning import science


E022_WD_RULES = [
    {"regex": "in_proj_dyn|fc_D|\\.D$", "weight_decay": 0.01, "lr_mult": 1.0},
    {"regex": "dt_bias|B_bias|C_bias|(B_norm|C_norm)\\.weight", "weight_decay": 0.0, "lr_mult": 1.0},
    {"regex": "bias", "weight_decay": 0.0},
    {"regex": "norm.*weight|gamma", "weight_decay": 0.0001},
    {"regex": "heads.*weight", "weight_decay": 0.0001},
]


def _e022_model_params() -> dict:
    return {
        "seq_length": 524288,
        "act_func": "silu",
        "trunk": [
            {"name": "ConvDNA", "out_channels": 384, "kernel_size": 13, "pool_size": 2},
            {
                "name": "ConvTower",
                "in_channels": 384,
                "out_channels": 768,
                "kernel_size": 5,
                "divisible_by": 64,
                "pool_size": 2,
                "repeat": 4,
            },
            {
                "name": "MBConvBlock",
                "channels": 768,
                "expand": 2.0,
                "kernel_size": 7,
                "gated": True,
                "dropout": 0.05,
                "layer_scale": 0.1,
            },
            {
                "name": "HydraTower",
                "version": 2,
                "channels": 768,
                "d_state": 1,
                "headdim": 64,
                "dropout": 0.05,
                "drop_path": 0.125,
                "drop_path_ramp": False,
                "repeat": 6,
                "layer_scale": 0.1,
            },
        ],
        "head_human": {"name": "Final", "in_channels": 768, "num_targets": 768},
        "head_mouse": {"name": "Final", "in_channels": 768, "num_targets": 384},
    }


def _c4_model_params() -> dict:
    return {
        "seq_length": 524288,
        "act_func": "silu",
        "trunk": [
            {
                "name": "StemConv2dCL",
                "in_channels": 4,
                "init_channels": 384,
                "out_channels": 768,
                "init_kernel_size": 13,
                "kernel_size": 5,
                "divisible_by": 64,
                "init_pool_size": 2,
                "pool_size": 2,
                "repeat": 4,
            },
            {
                "name": "MBConvBlock",
                "channels": 768,
                "expand": 2.0,
                "kernel_size": 7,
                "gated": True,
                "conv_impl": "shift",
                "dropout": 0.05,
                "layer_scale": 0.1,
            },
            {
                "name": "HydraTower",
                "version": 2,
                "channels": 768,
                "d_state": 32,
                "headdim": 64,
                "conv_impl": "shift",
                "dropout": 0.05,
                "drop_path": 0.125,
                "drop_path_ramp": False,
                "repeat": 6,
                "layer_scale": 0.1,
                "ffn_type": "swiglu",
                "ffn_expand": 4.0,
            },
        ],
        "head_human": {"name": "Final", "in_channels": 768, "num_targets": 768},
        "head_mouse": {"name": "Final", "in_channels": 768, "num_targets": 384},
    }


def _c6_model_params() -> dict:
    return {
        "seq_length": 524288,
        "act_func": "silu",
        "trunk": [
            {
                "name": "StemConv2dCL",
                "in_channels": 4,
                "init_channels": 384,
                "out_channels": 768,
                "init_kernel_size": 13,
                "kernel_size": 5,
                "divisible_by": 64,
                "init_pool_size": 2,
                "pool_size": 2,
                "repeat": 4,
            },
            {
                "name": "Conv3ResBlock",
                "channels": 768,
                "kernel_size": 3,
                "groups": 1,
                "num_convs": 1,
                "dropout": 0.05,
                "layer_scale": 0.1,
            },
            {
                "name": "HydraTower",
                "version": 2,
                "channels": 768,
                "d_state": 64,
                "headdim": 128,
                "conv_impl": "shift",
                "dropout": 0.05,
                "drop_path": 0.125,
                "drop_path_ramp": False,
                "repeat": 6,
                "layer_scale": 0.1,
                "ffn_type": "swiglu",
                "ffn_expand": 5.3333,
            },
        ],
        "head_human": {"name": "Final", "in_channels": 768, "num_targets": 768},
        "head_mouse": {"name": "Final", "in_channels": 768, "num_targets": 384},
    }


@pytest.mark.parametrize("train_mode", [True, False])
def test_stem_conv2d_cl_fp64_parity(train_mode):
    """StemConv2dCL matches ConvDNA + ConvTower in fp64 (forward, grads, BN running stats)."""
    torch.manual_seed(42)
    conv_dna = blocks.ConvDNA(
        out_channels=16, kernel_size=13, pool_size=2, act_func="silu"
    ).double()
    conv_tower = blocks.ConvTower(
        in_channels=16,
        out_channels=32,
        kernel_size=5,
        divisible_by=8,
        pool_size=2,
        repeat=4,
        act_func="silu",
    ).double()
    stem2d = blocks.StemConv2dCL(
        in_channels=4,
        init_channels=16,
        out_channels=32,
        init_kernel_size=13,
        kernel_size=5,
        divisible_by=8,
        init_pool_size=2,
        pool_size=2,
        repeat=4,
        act_func="silu",
    ).double()
    stem2d.copy_weights_from(conv_dna, conv_tower)

    # Verify channels_last memory format on Conv2d weights
    assert stem2d.conv_dna.weight.is_contiguous(memory_format=torch.channels_last)
    for c in stem2d.convs:
        assert c.weight.is_contiguous(memory_format=torch.channels_last)

    conv_dna.train(train_mode)
    conv_tower.train(train_mode)
    stem2d.train(train_mode)

    x1 = torch.randn(2, 4, 256, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1, _ = conv_tower(conv_dna(x1))
    y2 = stem2d(x2)
    assert y2.shape == y1.shape
    torch.testing.assert_close(y2, y1, atol=1e-11, rtol=1e-11)

    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)

    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(
        stem2d.conv_dna.weight.grad, conv_dna.conv.weight.grad.unsqueeze(2), atol=1e-11, rtol=1e-11
    )
    torch.testing.assert_close(
        stem2d.conv_dna.bias.grad, conv_dna.conv.bias.grad, atol=1e-11, rtol=1e-11
    )
    conv_blocks = [m for m in conv_tower.layers if not isinstance(m, nn.MaxPool1d)]
    for i, cb in enumerate(conv_blocks):
        torch.testing.assert_close(
            stem2d.norms[i].weight.grad, cb.norm.layer.weight.grad, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            stem2d.norms[i].bias.grad, cb.norm.layer.bias.grad, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            stem2d.convs[i].weight.grad, cb.conv.weight.grad.unsqueeze(2), atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            stem2d.norms[i].running_mean, cb.norm.layer.running_mean, atol=1e-11, rtol=1e-11
        )
        torch.testing.assert_close(
            stem2d.norms[i].running_var, cb.norm.layer.running_var, atol=1e-11, rtol=1e-11
        )


def test_stem_conv2d_cl_validation():
    with pytest.raises(ValueError):
        blocks.StemConv2dCL(norm_type="rms")
    with pytest.raises(ValueError):
        blocks.StemConv2dCL(kernel_size=4)


@pytest.mark.parametrize("norm_type", ["batch", "rms"])
def test_conv3_res_block_forward_backward(norm_type):
    torch.manual_seed(0)
    blk = blocks.Conv3ResBlock(
        channels=32, kernel_size=3, groups=1, num_convs=1, norm_type=norm_type, dropout=0.05, layer_scale=0.1
    )
    x = torch.randn(2, 32, 64, requires_grad=True)
    y = blk(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in blk.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_conv3_res_block_invalid_norm():
    with pytest.raises(ValueError):
        blocks.Conv3ResBlock(channels=32, norm_type="layer")


def test_swiglu_block_and_hidden_rounding():
    assert blocks._round_hidden(768, 4.0) == 3072
    assert blocks._round_hidden(768, 5.3333) == 4096
    assert blocks._round_hidden(768, 2.67) == 2048

    blk = blocks.SwiGLUBlock(channels=32, expand=4.0, dropout=0.05, drop_path=0.1, layer_scale=0.1)
    assert blk.hidden == 128
    x = torch.randn(2, 16, 32, requires_grad=True)
    y = blk(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert torch.isfinite(x.grad).all()

    blk_exp = blocks.SwiGLUBlock(channels=32, hidden=96)
    assert blk_exp.hidden == 96


def test_hydra_block_ffn_opt_in_and_invalid():
    b_off = blocks.HydraBlock(channels=64, version=2, d_state=1, headdim=32, layer_scale=0.1)
    assert b_off.ffn is None
    assert not any("ffn" in k for k in b_off.state_dict())

    b_on = blocks.HydraBlock(
        channels=64, version=2, d_state=1, headdim=32, layer_scale=0.1, ffn_type="swiglu", ffn_expand=4.0
    )
    assert b_on.ffn is not None
    assert b_on.ffn.hidden == 256
    assert any(k == "ffn.w12.weight" for k in b_on.state_dict())

    with pytest.raises(ValueError):
        blocks.HydraBlock(channels=64, ffn_type="unknown")


def test_default_off_e022_exact_param_count():
    p = _e022_model_params()
    p["verbose"] = False
    m = seqnn.SeqNN(p)
    n_params = sum(param.numel() for param in m.model.parameters())
    assert n_params == 32_356_336
    assert m.output_stride() == 32
    assert m.output_length() == 16384


@pytest.mark.parametrize(
    "builder,expected_params,expected_h",
    [
        (_c4_model_params, 75_410_224, 3072),
        (_c6_model_params, 88_160_344, 4096),
    ],
)
def test_c4_c6_build_restore_and_weight_decay(builder, expected_params, expected_h, tmp_path):
    p = builder()
    p["verbose"] = False
    m = seqnn.SeqNN(copy.deepcopy(p))
    n_params = sum(param.numel() for param in m.model.parameters())
    assert n_params == expected_params
    assert m.output_stride() == 32
    assert m.output_length() == 16384
    assert m.model.trunk[-1].blocks[0].ffn.hidden == expected_h

    # Verify weight_decay_rules assign every norm/gamma to 1e-4, bias to 0.0, weights to 0.01 (heads to 1e-4)
    groups = science.weight_decay_groups(
        list(m.model.named_parameters()), E022_WD_RULES, default_weight_decay=0.01, verbose=False
    )
    wd_by_name = {name: g["weight_decay"] for g in groups for name in g["names"]}
    for name, _ in m.model.named_parameters():
        if "ffn.w12.weight" in name or "ffn.w3.weight" in name:
            assert wd_by_name[name] == 0.01, f"{name} got {wd_by_name[name]}"
        elif "ffn.norm" in name or name.endswith(".gamma") or "norms." in name and name.endswith(".weight"):
            assert wd_by_name[name] == 0.0001, f"{name} got {wd_by_name[name]}"
        elif "bias" in name and not any(x in name for x in ("in_proj_dyn", "fc_D")):
            assert wd_by_name[name] == 0.0, f"{name} got {wd_by_name[name]}"
        elif name.startswith("heads") and name.endswith(".weight"):
            assert wd_by_name[name] == 0.0001, f"{name} got {wd_by_name[name]}"

    # State dict save + SeqNN.restore(strict=True) round-trip (plain and _orig_mod. prefixed)
    plain_path = tmp_path / "plain.pth"
    compiled_path = tmp_path / "compiled.pth"
    sd = m.model.state_dict()
    torch.save(sd, plain_path)
    torch.save({f"_orig_mod.{k}": v for k, v in sd.items()}, compiled_path)

    m2 = seqnn.SeqNN(copy.deepcopy(p))
    m2.restore(str(plain_path), strict=True)
    m3 = seqnn.SeqNN(copy.deepcopy(p))
    m3.restore(str(compiled_path), strict=True)
    for k, v in sd.items():
        torch.testing.assert_close(m2.model.state_dict()[k], v)
        torch.testing.assert_close(m3.model.state_dict()[k], v)
    # Channels-last weight format preserved after restore
    assert m3.model.trunk[0].conv_dna.weight.is_contiguous(memory_format=torch.channels_last)
