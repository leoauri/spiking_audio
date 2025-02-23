import torch
import pytest
from spiking_audio import LearnableLPF  # Adjust the import path as needed


def test_forward_2d_default():
    # For a 2D input, the filter should default to a zero initial state.
    # With init_alpha = 0.5 (i.e. alpha = sigmoid(0)=0.5),
    # the recurrence is: y[0] = 0.5*x[0], and for t>=1:
    # y[t] = 0.5*x[t] + 0.5*y[t-1].
    filter_lpf = LearnableLPF(num_channels=1, init_alpha=0.5)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    y = filter_lpf(x)  # shape: (1, 3)

    # Manually compute expected output:
    # y[0] = 0.5 * 1.0 = 0.5
    # y[1] = 0.5 * 2.0 + 0.5 * 0.5 = 1.0 + 0.25 = 1.25
    # y[2] = 0.5 * 3.0 + 0.5 * 1.25 = 1.5 + 0.625 = 2.125
    expected = torch.tensor([[0.5, 1.25, 2.125]])
    assert torch.allclose(y, expected, atol=1e-6)


def test_forward_3d_default():
    # Test a multi-channel (3D) input.
    filter_lpf = LearnableLPF(num_channels=2, init_alpha=0.5)
    # Create an input of shape (batch, time, channels)
    # For channel 0: [1, 2, 3] and channel 1: [10, 20, 30]
    x = torch.tensor([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]])
    y = filter_lpf(x)

    # Expected output per channel:
    # For channel 0: [0.5, 1.25, 2.125]
    # For channel 1: [5.0, 12.5, 21.25] (i.e. each value is 10 times channel 0)
    expected = torch.tensor([[[0.5, 5.0], [1.25, 12.5], [2.125, 21.25]]])
    assert torch.allclose(y, expected, atol=1e-6)


def test_forward_with_init_state_2d():
    # Test that providing an explicit initial state works as expected.
    filter_lpf = LearnableLPF(num_channels=1, init_alpha=0.5)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    # Let the initial state be 2.0 (for the single channel).
    init_state = torch.tensor([[2.0]])
    # Then:
    # y[0] = 0.5*1.0 + 0.5*2.0 = 0.5 + 1.0 = 1.5
    # y[1] = 0.5*2.0 + 0.5*1.5 = 1.0 + 0.75 = 1.75
    # y[2] = 0.5*3.0 + 0.5*1.75 = 1.5 + 0.875 = 2.375
    y = filter_lpf(x, init_state=init_state)
    expected = torch.tensor([[1.5, 1.75, 2.375]])
    assert torch.allclose(y, expected, atol=1e-6)


def test_invalid_input_shape():
    # Passing a tensor with more than 3 dimensions should raise a ValueError.
    filter_lpf = LearnableLPF(num_channels=1, init_alpha=0.5)
    x = torch.randn(1, 2, 3, 4)  # 4D tensor
    with pytest.raises(ValueError):
        filter_lpf(x)


def test_invalid_init_state_shape():
    # For a 3D input, init_state must have shape (batch, num_channels).
    filter_lpf = LearnableLPF(num_channels=2, init_alpha=0.5)
    x = torch.randn(1, 3, 2)
    wrong_init_state = torch.randn(1, 3)  # Incorrect shape (should be (1, 2))
    with pytest.raises(ValueError):
        filter_lpf(x, init_state=wrong_init_state)
