import torch
import pytest
from spiking_audio import LearnableDecayAdd  # Adjust the import if needed


def test_forward_2d_default():
    """
    Test that a 2D (single-channel) input produces the expected output
    when using the default zero initial state.

    For init_alpha=0.5, we have (1 - alpha)=0.5. With x = [1, 2, 3]:
      y[0] = 1 + 0.5*0 = 1.0
      y[1] = 2 + 0.5*1.0 = 2.5
      y[2] = 3 + 0.5*2.5 = 4.25
    """
    layer = LearnableDecayAdd(num_channels=1, init_alpha=0.5)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    expected = torch.tensor([[1.0, 2.5, 4.25]])
    y = layer(x)
    assert torch.allclose(y, expected, atol=1e-6)


def test_forward_3d_default():
    """
    Test a multi-channel (3D) input.

    For init_alpha=0.5 (thus, (1 - alpha)=0.5) and input:
      Channel 0: [1, 2, 3]   → y: [1, 2.5, 4.25]
      Channel 1: [10, 20, 30] → y: [10, 25, 42.5]
    """
    layer = LearnableDecayAdd(num_channels=2, init_alpha=0.5)
    x = torch.tensor([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]])
    expected = torch.tensor([[[1.0, 10.0], [2.5, 25.0], [4.25, 42.5]]])
    y = layer(x)
    assert torch.allclose(y, expected, atol=1e-6)


def test_forward_with_init_state_2d():
    """
    Test using an explicit initial state for a 2D input.

    For init_alpha=0.5 and init_state = [[2.0]]:
      y[0] = 1 + 0.5*2 = 2.0
      y[1] = 2 + 0.5*2 = 3.0
      y[2] = 3 + 0.5*3 = 4.5
    """
    layer = LearnableDecayAdd(num_channels=1, init_alpha=0.5)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    init_state = torch.tensor([[2.0]])
    expected = torch.tensor([[2.0, 3.0, 4.5]])
    y = layer(x, init_state=init_state)
    assert torch.allclose(y, expected, atol=1e-6)


def test_invalid_input_shape():
    """
    Check that passing an input tensor with an unsupported number of dimensions
    raises a ValueError.
    """
    layer = LearnableDecayAdd(num_channels=1, init_alpha=0.5)
    x = torch.randn(1, 2, 3, 4)  # 4D tensor is invalid
    with pytest.raises(ValueError):
        layer(x)


def test_invalid_init_state_shape():
    """
    Check that providing an init_state with an invalid shape raises a ValueError.
    """
    layer = LearnableDecayAdd(num_channels=2, init_alpha=0.5)
    x = torch.randn(1, 3, 2)
    wrong_init_state = torch.randn(1, 3)  # Should be shape (1,2)
    with pytest.raises(ValueError):
        layer(x, init_state=wrong_init_state)
