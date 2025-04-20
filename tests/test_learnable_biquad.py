import pytest
from spiking_audio import LearnableBiquad
import torch


def test_biquad_gradients():
    filt = LearnableBiquad(num_channels=2)
    x = torch.randn(3, 50, 2, requires_grad=True)
    y = filt(x)
    loss = y.pow(2).mean()
    loss.backward()

    for name, param in filt.named_parameters():
        # 1) Was a gradient computed at all?
        assert param.grad is not None, f"Gradient for {name} is None"
        # 2) Does it have the right shape?
        assert param.grad.shape == param.shape, (
            f"Gradient for {name} has wrong shape: "
            f"{param.grad.shape} vs {param.shape}"
        )
        # 3) (Optional) Make sure it's not identically zero
        assert param.grad.abs().sum() > 0, f"Gradient for {name} is all zeros"