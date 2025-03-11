import torch
import torch.nn as nn


class LearnableDecayAdd(nn.Module):
    def __init__(self, num_channels=1, init_alpha=0.5, init_noise=None):
        """
        Initialize the Learnable Decay-Add layer with per-channel learnable alpha.

        At each time step, the layer decays the previous output towards zero and adds the current input.
        The recurrence is defined as:
            y[t] = x[t] + (1 - alpha) * y[t-1],
        with the initial condition:
            y[0] = x[0] + (1 - alpha) * init_state,
        where if no init_state is provided, it defaults to zero.

        Args:
            num_channels (int): Number of channels in the input signal.
            init_alpha (float or list/tensor): Initial alpha value(s). If a single float is provided,
                                                the same value is used for all channels.
            init_noise (float): Amount of gaussian noise to apply to initial alpha values. Value is
                                in the logit domain.
        """
        super(LearnableDecayAdd, self).__init__()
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
        if init_noise:
            logit_alpha += torch.randn(num_channels) * init_noise

        self.logit_alpha = nn.Parameter(logit_alpha)

    def forward(self, x, init_state=None):
        """
        Apply the decay-add operation to an input sequence using an explicit initial state.

        The recurrence is:
            y[0] = x[0] + (1 - alpha) * init_state,
            y[t] = x[t] + (1 - alpha) * y[t-1]  for t >= 1.
        If init_state is not provided, a zero state is assumed.

        Args:
            x (Tensor): Input tensor with shape:
                        - (batch, time) for single-channel signals, or
                        - (batch, time, channels) for multi-channel signals.
            init_state (Tensor, optional): Tensor of shape (batch, num_channels) to be used
                                           as the initial state. If None, a zero state is used.

        Returns:
            Tensor: The output tensor with the same shape as x.
        """
        # Compute per-channel alpha and reshape for broadcasting.
        alpha = torch.sigmoid(self.logit_alpha)

        squeeze = False
        # Process 2D input (batch, time) as single-channel data.
        if x.dim() == 2:
            x = x.unsqueeze(-1)
            squeeze = True
        elif x.dim() != 3:
            raise ValueError(
                "Unsupported input shape. Expected (batch, time) or (batch, time, channels)."
            )

        batch_size, seq_len, channels = x.shape
        if channels != self.num_channels:
            raise ValueError(
                f"Expected input with {self.num_channels} channels, but got {channels} channels."
            )
        y = torch.empty_like(x)

        # If no initial state is provided, assume zeros.
        if init_state is None:
            init_state = torch.zeros(
                batch_size, self.num_channels, device=x.device, dtype=x.dtype
            )
        else:
            if init_state.shape != (batch_size, self.num_channels):
                raise ValueError("init_state must have shape (batch, num_channels)")

        y_list = []
        # Compute the first output
        y_prev = x[:, 0, :] + (1 - alpha) * init_state
        y_list.append(y_prev)
        for t in range(1, seq_len):
            y_prev = x[:, t, :] + (1 - alpha) * y_prev
            y_list.append(y_prev)
        # Stack the outputs along the time dimension
        y = torch.stack(y_list, dim=1)

        return y.squeeze(-1) if squeeze else y
