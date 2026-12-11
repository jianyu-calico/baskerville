"""The speed options (conv_impl="shift", channels_last, compile_mode) change kernels, not results."""

import pytest
import torch
from torch import nn

from baskerville import blocks, layers


@pytest.mark.parametrize("k", [3, 7])
def test_depthwise_shift_matches_conv1d(k):
    torch.manual_seed(0)
    c, length = 12, 50
    conv = nn.Conv1d(c, c, k, padding=k // 2, groups=c, bias=True).double()
    x = torch.randn(2, length, c, dtype=torch.float64, requires_grad=True)
    ref = conv(x.transpose(1, 2)).transpose(1, 2)
    out = layers.depthwise_conv1d_shift(x, conv)
    torch.testing.assert_close(out, ref)
    g = torch.randn_like(ref)
    gx_ref, gw_ref, gb_ref = torch.autograd.grad(ref, [x, conv.weight, conv.bias], g)
    gx, gw, gb = torch.autograd.grad(out, [x, conv.weight, conv.bias], g)
    torch.testing.assert_close(gx, gx_ref)
    torch.testing.assert_close(gw, gw_ref)
    torch.testing.assert_close(gb, gb_ref)


def test_depthwise_shift_same_padding_and_dtype():
    conv = nn.Conv1d(8, 8, 7, padding="same", groups=8)
    x = torch.randn(1, 20, 8)
    ref = conv(x.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(layers.depthwise_conv1d_shift(x, conv), ref, rtol=1e-5, atol=1e-5)
    assert layers.depthwise_conv1d_shift(x.bfloat16(), conv).dtype == torch.bfloat16


def test_depthwise_shift_rejects_even_or_dense():
    with pytest.raises(ValueError):
        layers.depthwise_conv1d_shift(torch.randn(1, 10, 4), nn.Conv1d(4, 4, 4, groups=4))
    with pytest.raises(ValueError):
        layers.depthwise_conv1d_shift(torch.randn(1, 10, 4), nn.Conv1d(4, 4, 3, padding=1))


def test_mbconv_shift_matches_native():
    torch.manual_seed(0)
    a = blocks.MBConvBlock(16, expand=2.0, kernel_size=7, gated=True, layer_scale=0.1).double()
    b = blocks.MBConvBlock(16, expand=2.0, kernel_size=7, gated=True, layer_scale=0.1, conv_impl="shift").double()
    b.load_state_dict(a.state_dict())  # the option adds no parameters
    x = torch.randn(2, 16, 40, dtype=torch.float64)
    torch.testing.assert_close(b(x, 0), a(x, 0))
    with pytest.raises(ValueError):
        blocks.MBConvBlock(16, conv_impl="fast")


def test_conv_tower_channels_last_matches():
    torch.manual_seed(0)
    kw = dict(in_channels=8, out_channels=16, kernel_size=5, divisible_by=4, pool_size=2, repeat=2)
    a = blocks.ConvTower(**kw).double().eval()
    b = blocks.ConvTower(channels_last=True, **kw).double().eval()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 8, 64, dtype=torch.float64)
    torch.testing.assert_close(b(x), a(x))
    d1 = blocks.ConvDNA(out_channels=8, kernel_size=5, pool_size=2).double().eval()
    d2 = blocks.ConvDNA(out_channels=8, kernel_size=5, pool_size=2, channels_last=True).double().eval()
    d2.load_state_dict(d1.state_dict())
    x = torch.randn(2, 4, 64, dtype=torch.float64)
    torch.testing.assert_close(d2(x), d1(x))


def test_channels_last_1d_layout():
    x = torch.randn(2, 3, 5)
    y = blocks.channels_last_1d(x)
    assert y.stride(1) == 1 and torch.equal(y, x)
    assert blocks.channels_last_1d(y) is y
