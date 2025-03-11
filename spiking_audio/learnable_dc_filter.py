import torch
import torch.nn as nn


class LearnableDCFilter(nn.Module):
    def __init__(self, num_channels=1, init_R=0.995, init_noise=None):
        """
        Initialize a learnable DC-blocking filter.

        The filter is defined by the recurrence:

            y[0] = x[0] - x[0] + R * init_state = R * init_state,
            y[t] = x[t] - x[t-1] + R * y[t-1] for t >= 1.

        For a constant input and zero init_state, this yields y = 0.

        Args:
            num_channels (int): Number of channels.
            init_R (float or list/tensor): Initial value(s) for R (should be in (0,1)).
            init_noise (float, optional): If provided, Gaussian noise (in the R domain)
                                          is added before computing the logit.
        """
        super(LearnableDCFilter, self).__init__()
        self.num_channels = num_channels

        # Process initial R: either a single value or a vector.
        if isinstance(init_R, (float, int)):
            init_R = torch.full((num_channels,), float(init_R))
        else:
            init_R = torch.tensor(init_R, dtype=torch.float32)
            if init_R.numel() != num_channels:
                raise ValueError("Length of init_R must equal num_channels.")

        # Parameterize in the logit domain.
        # (Assumes init_R is in (0,1); otherwise you might need to clip or otherwise adjust.)
        logit_R = torch.log(init_R / (1 - init_R))
        if init_noise:
            logit_R += torch.randn(num_channels) * init_noise

        self.logit_R = nn.Parameter(logit_R)

    def forward(self, x, init_state=None):
        """
        Apply the DC-blocking filter.

        Args:
            x (Tensor): Input tensor of shape either (batch, time) for a single-channel
                        signal or (batch, time, channels) for multi-channel signals.
            init_state (Tensor, optional): Tensor of shape (batch, num_channels) to be used
                                           as the initial state (interpreted as y[-1]). If None,
                                           a zero state is assumed.

        Returns:
            Tensor: Filtered output with the same shape as x.
        """
        squeeze = False
        if x.dim() == 2:
            # Convert (batch, time) to (batch, time, 1)
            x = x.unsqueeze(-1)
            squeeze = True
        elif x.dim() != 3:
            raise ValueError(
                "Unsupported input shape. Expected (batch, time) or (batch, time, channels)."
            )

        batch_size, seq_len, channels = x.shape
        if channels != self.num_channels:
            raise ValueError(
                f"Expected input with {self.num_channels} channels, but got {channels}."
            )

        # Compute R from logit_R; shape (num_channels,)
        R = torch.sigmoid(self.logit_R)
        # For multiplication, unsqueeze to shape (1, num_channels)
        R_b = R.unsqueeze(0)

        # Set up the initial state
        if init_state is None:
            init_state = torch.zeros(
                batch_size, self.num_channels, device=x.device, dtype=x.dtype
            )
        else:
            if init_state.shape != (batch_size, self.num_channels):
                raise ValueError("init_state must have shape (batch, num_channels)")

        # Build the recurrence without in-place modifications.
        # For t=0, we define:
        #   y[0] = x[:,0,:] - x[:,0,:] + R * init_state = R * init_state.
        y_list = []
        y_prev = R_b * init_state  # shape: (batch, num_channels)
        y_list.append(y_prev)

        # For t >= 1, use the recurrence:
        #   y[t] = x[:,t,:] - x[:,t-1,:] + R * y[t-1]
        for t in range(1, seq_len):
            y_prev = x[:, t, :] - x[:, t - 1, :] + R_b * y_prev
            y_list.append(y_prev)

        # Stack along the time dimension.
        y = torch.stack(y_list, dim=1)  # shape: (batch, time, num_channels)
        if squeeze:
            y = y.squeeze(-1)
        return y
