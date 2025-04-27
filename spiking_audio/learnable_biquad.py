import torch
import torch.nn as nn
import math

class LearnableBiquad(nn.Module):
    def __init__(
        self,
        num_channels: int,
        init_b: tuple = (1.0, 0.0, 0.0),
        init_r: float = 0.9,
        init_theta: float = 0.5,
        init_noise: float = None,
    ):
        """
        A learnable 2nd-order IIR (biquad) filter with per‑channel parameters.

        The transfer function is:
            H(z) = (b0 + b1 z^{-1} + b2 z^{-2})
                   / (1 - 2 r cosθ z^{-1} + r^2 z^{-2})

        with recurrence:
            y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2]
                   + (2 r cosθ) y[n-1] - (r^2) y[n-2]

        We parametrize:
          •   b0,b1,b2   — unconstrained learnable (one per channel)
          •   r         = sigmoid(logit_r) ∈ (0,1)
          •   θ         = π · sigmoid(raw_theta) ∈ (0,π)
        """
        super().__init__()
        self.num_channels = num_channels

        # --- Numerator parameters (b0,b1,b2) ---
        init_b = torch.tensor(init_b, dtype=torch.float32)
        if init_b.numel() != 3:
            raise ValueError("init_b must be a length‑3 tuple or tensor")
        # one set of b per channel
        self.b = nn.Parameter(init_b.view(1, 3).repeat(num_channels, 1))  # shape (C,3)

        # --- Denominator parameters (r, θ) ---
        # initialize logit_r so that sigmoid(logit_r) = init_r
        init_r = torch.full((num_channels,), init_r, dtype=torch.float32)
        logit_r = torch.log(init_r / (1 - init_r))
        # initialize raw_theta so that π·sigmoid(raw_theta) = init_theta
        init_theta = torch.full((num_channels,), init_theta, dtype=torch.float32)
        raw_theta = torch.log(init_theta / (math.pi - init_theta))
        
        if init_noise is not None:
            logit_r   = logit_r   + torch.randn_like(logit_r)   * init_noise
            raw_theta = raw_theta + torch.randn_like(raw_theta) * init_noise

        self.logit_r    = nn.Parameter(logit_r)       # unconstrained
        self.raw_theta  = nn.Parameter(raw_theta)     # unconstrained

    def forward(self, x: torch.Tensor, init_state: torch.Tensor = None):
        """
        Args:
            x: Tensor of shape
               - (batch, time)          for single‑channel
               - (batch, time, channels) for multi‑channel
            init_state: optional Tensor of shape (batch, channels, 2)
               giving [y[n‑1], y[n‑2]] for each channel & batch. If None, zeros are used.
        Returns:
            y: same shape as x, the filtered output
        """
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(-1)   # (B, T, 1)
            squeeze = True
        elif x.dim() != 3:
            raise ValueError("Expected x of shape (B,T) or (B,T,C)")
        
        B, T, C = x.shape
        if C != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels but got {C}")

        # compute denominator coeffs
        r     = torch.sigmoid(self.logit_r)               # (C,)
        theta = math.pi * torch.sigmoid(self.raw_theta)   # (C,)
        a1 =  2 * r * torch.cos(theta)   # coefficient for y[n-1]
        a2 = -r * r                       # coefficient for y[n-2]
        # broadcast to (1,C)
        a1_b = a1.view(1, C)
        a2_b = a2.view(1, C)

        # numerator coeffs
        # b has shape (C,3), so:
        b0 = self.b[:, 0].view(1, C)
        b1 = self.b[:, 1].view(1, C)
        b2 = self.b[:, 2].view(1, C)

        # initial states
        if init_state is None:
            y_nm1 = torch.zeros(B, C, device=x.device, dtype=x.dtype)
            y_nm2 = torch.zeros(B, C, device=x.device, dtype=x.dtype)
        else:
            if init_state.shape != (B, C, 2):
                raise ValueError("init_state must have shape (batch, channels, 2)")
            # unpack
            y_nm1 = init_state[..., 0]  # y[n-1]
            y_nm2 = init_state[..., 1]  # y[n-2]

        outputs = []
        for t in range(T):
            x_n   = x[:, t, :]                      # (B,C)
            x_nm1 = x[:, t-1, :] if t>0 else 0*x_n  # (B,C)
            x_nm2 = x[:, t-2, :] if t>1 else 0*x_n

            y_n = (b0 * x_n
                   + b1 * x_nm1
                   + b2 * x_nm2
                   + a1_b * y_nm1
                   + a2_b * y_nm2)

            outputs.append(y_n)
            y_nm2, y_nm1 = y_nm1, y_n

        y = torch.stack(outputs, dim=1)  # (B,T,C)
        if squeeze:
            y = y.squeeze(-1)             # (B,T)
        return y

def biquad_init(
    layer,
    b_std: float = 0.1,
    r_range: tuple = (0.1, 0.9),
    theta_range: tuple = (0.0, math.pi),
):
    """
    Randomize a LearnableBiquad in a “lottery-ticket” way:

      • b0,b1,b2 ~ Normal(0, b_std)
      • r  ~ Uniform(r_range)
      • θ  ~ Uniform(theta_range)

    This covers a broad family of stable filters out of the box.
    """
    C = layer.num_channels
    with torch.no_grad():
        # 1) Numerator coefficients b0,b1,b2
        #    Normal(0, b_std)
        layer.b.normal_(0.0, b_std)       # shape (C,3)

        # 2) Poles: r ∈ (0,1)
        r = torch.rand(C) * (r_range[1] - r_range[0]) + r_range[0]
        logit_r = torch.log(r / (1 - r))
        layer.logit_r.copy_(logit_r)

        # 3) Pole angles θ ∈ (0,π)
        theta = torch.rand(C) * (theta_range[1] - theta_range[0]) \
                + theta_range[0]
        # our parametrization is θ = π·sigmoid(raw_theta)
        # so sigmoid(raw_theta) = θ/π ⇒ raw_theta = logit(θ/π)
        scaled = theta / math.pi
        raw_theta = torch.log(scaled / (1 - scaled))
        layer.raw_theta.copy_(raw_theta)