import torch
import pytest
from spiking_audio import LearnableDCFilter  # Adjust the import path as needed


def test_dc_filter_removes_dc_2d():
    """
    For a constant (DC) input signal (2D: batch x time) the DC filter
    should remove the constant offset, i.e. output should be (near) zero.
    """
    # Create the filter with a fixed initial R (e.g., 0.995) and no noise.
    filter_dc = LearnableDCFilter(num_channels=1, init_R=0.995, init_noise=None)
    # Create a constant input: all ones.
    x = torch.ones(2, 10)
    y = filter_dc(x)
    expected = torch.zeros(2, 10)
    assert torch.allclose(y, expected, atol=1e-6), f"Got {y}, expected {expected}"


def test_dc_filter_removes_dc_3d():
    """
    For a constant (DC) input signal (3D: batch x time x channels) the DC filter
    should remove the DC offset.
    """
    filter_dc = LearnableDCFilter(num_channels=2, init_R=0.995, init_noise=None)
    # Create a constant input: channel 0 = 1, channel 1 = 10.
    x = torch.tensor([[[1.0, 10.0]]]).expand(2, 10, 2).clone()
    y = filter_dc(x)
    expected = torch.zeros(2, 10, 2)
    assert torch.allclose(y, expected, atol=1e-6), f"Got {y}, expected {expected}"


def test_dc_filter_backprop():
    """
    Test that for a 2D input the learnable parameter (R, stored as logit_R)
    receives a nonzero gradient.
    """
    filter_dc = LearnableDCFilter(num_channels=1, init_R=0.995, init_noise=0.1)
    x = torch.randn(2, 10, requires_grad=True)
    y = filter_dc(x)
    loss = y.sum()
    loss.backward()
    assert filter_dc.logit_R.grad is not None, "Gradient for logit_R is None."
    assert (filter_dc.logit_R.grad.abs() > 1e-8).any(), "Gradient for logit_R is zero."


def test_dc_filter_backprop_with_noise_init_state():
    """
    Test that for a 3D input with an explicitly provided init_state,
    gradients flow to logit_R.
    """
    filter_dc = LearnableDCFilter(num_channels=3, init_R=0.995, init_noise=0.1)
    x = torch.randn(2, 10, 3, requires_grad=True)
    init_state = torch.randn(2, 3, requires_grad=True)
    y = filter_dc(x, init_state=init_state)
    loss = y.sum()
    loss.backward()
    assert (
        filter_dc.logit_R.grad is not None
    ), "Gradient for logit_R is None with init_state."
    assert (
        filter_dc.logit_R.grad.abs() > 1e-8
    ).any(), "Gradient for logit_R is zero with init_state."


def test_dc_filter_backprop_with_init_state():
    """
    Test that for a 3D input with an explicitly provided init_state,
    gradients flow to logit_R.
    """
    filter_dc = LearnableDCFilter(num_channels=3, init_R=0.995)
    x = torch.randn(2, 10, 3, requires_grad=True)
    init_state = torch.randn(2, 3, requires_grad=True)
    y = filter_dc(x, init_state=init_state)
    loss = y.sum()
    loss.backward()
    assert (
        filter_dc.logit_R.grad is not None
    ), "Gradient for logit_R is None with init_state."
    assert (
        filter_dc.logit_R.grad.abs() > 1e-8
    ).any(), "Gradient for logit_R is zero with init_state."
