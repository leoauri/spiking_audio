import torch
import torch.nn as nn
import math

class Noise(nn.Module):
    def __init__(self, num_channels=1, init_db=-60.0):
        """
        Adds zero‑mean Gaussian noise with a learnable standard deviation.
        
        init_db: initial noise level in dBFS (i.e. relative to a unit‑amplitude signal).
        """
        super().__init__()
        # Convert dB → linear σ:  σ = 10^(dB/20)
        init_sigma = 10 ** (init_db / 20)
        # Work in log‑domain so σ = exp(log_sigma) > 0
        init_log_sigma = math.log(init_sigma)
        # one log‑sigma parameter per channel
        self.log_sigma = nn.Parameter(torch.full((num_channels,), init_log_sigma))

    def forward(self, x):
        """
        x: Tensor of shape (batch, time) or (batch, time, channels)
        noise is broadcast along batch+time dims.
        """
        sigma = self.log_sigma.exp()  # shape: (channels,)
        if x.dim() == 2:
            # single-channel case
            sigma = sigma.view(1, 1)      # (1,1)
        else:
            # multi‑channel: x is (B,T,C)
            sigma = sigma.view(1, 1, -1)  # (1,1,C)
        noise = torch.randn_like(x) * sigma
        return x + noise