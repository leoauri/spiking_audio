import torch
import torch.nn as nn


class LearnableLPF(nn.Module):
    def __init__(self, num_channels=1, init_alpha=0.5):
        """
        Initialize the Learnable Low-Pass Filter with per-channel learnable alpha.

        Args:
            num_channels (int): Number of channels in the input signal.
            init_alpha (float or list/tensor): Initial alpha value(s). If a single float is provided,
                                                the same value is used for all channels.
        """
        super(LearnableLPF, self).__init__()
        self.num_channels = num_channels

        # Process the initial alpha: either a single value or one per channel.
        if isinstance(init_alpha, (float, int)):
            init_alpha = torch.full((num_channels,), float(init_alpha))
        else:
            init_alpha = torch.tensor(init_alpha, dtype=torch.float32)
            if init_alpha.numel() != num_channels:
                raise ValueError("Length of init_alpha must equal num_channels.")

        # Parameterize in the logit domain so that after applying the sigmoid,
        # each channel's alpha lies in the interval (0, 1).
        logit_alpha = torch.log(init_alpha / (1 - init_alpha))
        self.logit_alpha = nn.Parameter(logit_alpha)

    def forward(self, x, init_state=None):
        """
        Apply the low-pass filter to an input sequence using an explicit initial state.

        The recurrence is defined as:
            y[t] = alpha * x[t] + (1 - alpha) * y[t-1],
        with the initial condition chosen as:
            - If init_state is provided, then:
                  y[0] = alpha * x[0] + (1 - alpha) * init_state.
            - Otherwise, y[0] = x[0].

        Args:
            x (Tensor): Input tensor with shape:
                        - (batch, time) for a single-channel signal, or
                        - (batch, time, channels) for multi-channel signals.
            init_state (Tensor, optional): Tensor of shape (batch, num_channels) to be used
                                           as the initial state. If None, the filter initializes
                                           with the first sample of x.

        Returns:
            Tensor: Filtered output with the same shape as x.
        """
        # Compute per-channel alpha and reshape for broadcasting.
        alpha = torch.sigmoid(self.logit_alpha).view(1, 1, self.num_channels)

        if x.dim() == 2:
            # Single-channel: unsqueeze to shape (batch, time, 1)
            x = x.unsqueeze(-1)
            batch_size, seq_len, _ = x.shape
            y = torch.empty_like(x)
            if init_state is None:
                y[:, 0, :] = x[:, 0, :]
            else:
                if init_state.shape != (batch_size, self.num_channels):
                    raise ValueError("init_state must have shape (batch, num_channels)")
                y[:, 0, :] = alpha * x[:, 0, :] + (1 - alpha) * init_state
            for t in range(1, seq_len):
                y[:, t, :] = alpha * x[:, t, :] + (1 - alpha) * y[:, t - 1, :]
            return y.squeeze(-1)

        elif x.dim() == 3:
            batch_size, seq_len, channels = x.shape
            if channels != self.num_channels:
                raise ValueError(
                    f"Expected input with {self.num_channels} channels, but got {channels} channels."
                )
            y = torch.empty_like(x)
            if init_state is None:
                y[:, 0, :] = x[:, 0, :]
            else:
                if init_state.shape != (batch_size, self.num_channels):
                    raise ValueError("init_state must have shape (batch, num_channels)")
                y[:, 0, :] = alpha * x[:, 0, :] + (1 - alpha) * init_state
            for t in range(1, seq_len):
                y[:, t, :] = alpha * x[:, t, :] + (1 - alpha) * y[:, t - 1, :]
            return y

        else:
            raise ValueError(
                "Unsupported input shape. Expected (batch, time) or (batch, time, channels)."
            )
