import torch
import pytest
from spiking_audio import LearnableLPF, LearnableDecayAdd


def test_lpf_backprop_3d():
    """
    Test that a 3D input (batch, time, channels) passed through LearnableLPF
    produces non-None, non-zero gradients for the learnable parameter.
    """
    # Create the layer and an input with requires_grad.
    layer = LearnableLPF(num_channels=3, init_alpha=0.5, init_noise=0.1)
    x = torch.randn(2, 10, 3, requires_grad=True)

    # Forward pass through the layer.
    y = layer(x)
    loss = y.sum()  # a simple loss

    # Backward pass.
    loss.backward()

    # Check that logit_alpha has received a gradient.
    assert layer.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    # Optionally check that the gradient is not (almost) zero.
    assert (
        layer.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


def test_lpf_backprop_2d():
    """
    Test that a 2D input (batch, time) passed through LearnableLPF
    produces non-None, non-zero gradients for the learnable parameter.
    """
    layer = LearnableLPF(num_channels=1, init_alpha=0.5, init_noise=0.1)
    x = torch.randn(2, 10, requires_grad=True)  # 2D input (batch, time)
    y = layer(x)
    loss = y.sum()
    loss.backward()

    assert layer.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        layer.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


def test_decayadd_backprop_3d():
    """
    Test that a 3D input passed through LearnableDecayAdd produces non-None,
    non-zero gradients for the learnable parameter.
    """
    layer = LearnableDecayAdd(num_channels=3, init_alpha=0.5, init_noise=0.1)
    x = torch.randn(2, 10, 3, requires_grad=True)
    y = layer(x)
    loss = y.sum()
    loss.backward()

    assert layer.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        layer.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


def test_decayadd_backprop_2d():
    """
    Test that a 2D input passed through LearnableDecayAdd produces non-None,
    non-zero gradients for the learnable parameter.
    """
    layer = LearnableDecayAdd(num_channels=1, init_alpha=0.5, init_noise=0.1)
    x = torch.randn(2, 10, requires_grad=True)
    y = layer(x)
    loss = y.sum()
    loss.backward()

    assert layer.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        layer.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


# Tests for LearnableLPF with provided init_state


def test_lpf_backprop_with_init_state_2d():
    """
    Test that for a 2D input with a provided init_state,
    gradients propagate to logit_alpha.
    """
    model = LearnableLPF(num_channels=1, init_alpha=0.5, init_noise=0.1)
    # Create a 2D input: (batch, time)
    x = torch.randn(2, 10, requires_grad=True)
    # Provide an explicit initial state of shape (batch, num_channels)
    init_state = torch.randn(2, 1, requires_grad=True)
    y = model(x, init_state=init_state)
    loss = y.sum()
    loss.backward()
    assert model.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        model.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


def test_lpf_backprop_with_init_state_3d():
    """
    Test that for a 3D input with a provided init_state,
    gradients propagate to logit_alpha.
    """
    model = LearnableLPF(num_channels=3, init_alpha=0.5, init_noise=0.1)
    # Create a 3D input: (batch, time, channels)
    x = torch.randn(2, 10, 3, requires_grad=True)
    init_state = torch.randn(2, 3, requires_grad=True)
    y = model(x, init_state=init_state)
    loss = y.sum()
    loss.backward()
    assert model.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        model.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


# Tests for LearnableDecayAdd with provided init_state


def test_decayadd_backprop_with_init_state_2d():
    """
    Test that for a 2D input with a provided init_state,
    gradients propagate to logit_alpha in LearnableDecayAdd.
    """
    model = LearnableDecayAdd(num_channels=1, init_alpha=0.5, init_noise=0.1)
    x = torch.randn(2, 10, requires_grad=True)
    init_state = torch.randn(2, 1, requires_grad=True)
    y = model(x, init_state=init_state)
    loss = y.sum()
    loss.backward()
    assert model.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        model.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."


def test_decayadd_backprop_with_init_state_3d():
    """
    Test that for a 3D input with a provided init_state,
    gradients propagate to logit_alpha in LearnableDecayAdd.
    """
    model = LearnableDecayAdd(num_channels=3, init_alpha=0.5, init_noise=0.1)
    x = torch.randn(2, 10, 3, requires_grad=True)
    init_state = torch.randn(2, 3, requires_grad=True)
    y = model(x, init_state=init_state)
    loss = y.sum()
    loss.backward()
    assert model.logit_alpha.grad is not None, "Gradient for logit_alpha is None."
    assert (
        model.logit_alpha.grad.abs() > 1e-8
    ).any(), "Gradient for logit_alpha is zero."
