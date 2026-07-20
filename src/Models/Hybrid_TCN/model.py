"""
model.py
========
A standard Temporal Convolutional Network (TCN): a stack of causal, dilated
1D convolution blocks with residual connections (Bai et al., 2018 -- "An
Empirical Evaluation of Generic Convolutional and Recurrent Networks for
Sequence Modeling"). Dilation doubles each layer (1, 2, 4, 8, ...) so the
receptive field grows exponentially with depth while still only looking at
the past (causal), which matters here since at inference time you only ever
have IMU data up to "now."

On top of the TCN backbone sits PoseTCN, which takes the backbone's output
at the final (most recent) timestep and maps it to two things:
  - dpos:  3D position change over the window, in the frame the window
           started in
  - drot:  a unit quaternion representing the rotation change over the
           window (also expressed relative to the window's starting frame)

See train_tcn.py for why the targets are window-relative deltas rather than
absolute position/orientation.
"""

import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    """Removes the trailing `chomp_size` timesteps that symmetric padding
    adds, which is what turns a normal (acausal) padded conv into a causal
    one -- output at time t then only depends on inputs at times <= t."""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, dilation, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout1d(dropout),
            nn.Conv1d(n_outputs, n_outputs, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout1d(dropout),
        )
        # 1x1 conv to match channel counts for the residual add, only when needed
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(num_channels):
            dilation = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout=dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, channels, time)
        return self.network(x)


def compute_receptive_field(kernel_size, num_levels):
    """How many past timesteps the network's output at time t actually
    depends on. IMPORTANT: if this is smaller than your window size, the
    model silently ignores the earliest part of every window -- it never
    gets a chance to use that data at all. Check this before training,
    not after wondering why results are mediocre.
    """
    return 1 + 2 * (kernel_size - 1) * (2 ** num_levels - 1)


class PoseTCN(nn.Module):
    """IMU window (batch, channels, time) -> (dpos [batch,3], drot unit-quat [batch,4])"""

    def __init__(self, num_inputs, num_channels=(32, 32, 64, 64), kernel_size=3, dropout=0.2):
        super().__init__()
        self.tcn = TemporalConvNet(num_inputs, list(num_channels), kernel_size=kernel_size, dropout=dropout)
        feat_dim = num_channels[-1]
        self.pos_head = nn.Sequential(
            nn.Linear(feat_dim, 32), nn.ReLU(), nn.Linear(32, 3)
        )
        self.rot_head = nn.Sequential(
            nn.Linear(feat_dim, 32), nn.ReLU(), nn.Linear(32, 4)
        )

    def forward(self, x):
        # x: (batch, channels, time)
        feats = self.tcn(x)                # (batch, feat_dim, time)
        last = feats[:, :, -1]             # features at the most recent timestep
        dpos = self.pos_head(last)         # (batch, 3)
        drot_raw = self.rot_head(last)     # (batch, 4)
        drot = drot_raw / drot_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return dpos, drot


def quaternion_loss(q_pred, q_true):
    """1 - |dot product|, averaged over the batch.

    q_pred is assumed already unit-normalized (PoseTCN does this). The
    absolute value handles the quaternion double-cover: q and -q represent
    the identical rotation, so without abs() the loss would incorrectly
    penalize a perfectly correct prediction that happened to land on the
    opposite sign. Loss is 0 when the rotations match exactly (up to sign)
    and rises smoothly towards 1 as they diverge -- not a true geodesic
    angle, but well-behaved and cheap; swap in arccos(|dot|) if you want the
    actual angular error instead.
    """
    dot = (q_pred * q_true).sum(dim=-1)
    return (1.0 - dot.abs()).mean()


def pose_loss(dpos_pred, dpos_true, drot_pred, drot_true, rot_weight=1.0):
    pos_loss = torch.nn.functional.mse_loss(dpos_pred, dpos_true)
    rot_loss = quaternion_loss(drot_pred, drot_true)
    total = pos_loss + rot_weight * rot_loss
    return total, pos_loss.detach(), rot_loss.detach()


class PositionTCN(nn.Module):
    """Position-only variant: same TCN backbone as PoseTCN, but no rotation
    head. Rotation isn't predicted at all -- use the onboard IMU quaternion
    directly at inference time instead (it's still fed in as an *input*
    feature here, same as PoseTCN, just not used as an output target).

    This exists as a separate class rather than a flag on PoseTCN so an
    existing PoseTCN checkpoint stays fully valid and untouched -- nothing
    about the original class changes.
    """

    def __init__(self, num_inputs, num_channels=(32, 32, 64, 64), kernel_size=3, dropout=0.2):
        super().__init__()
        self.tcn = TemporalConvNet(num_inputs, list(num_channels), kernel_size=kernel_size, dropout=dropout)
        feat_dim = num_channels[-1]
        self.pos_head = nn.Sequential(
            nn.Linear(feat_dim, 32), nn.ReLU(), nn.Linear(32, 3)
        )

    def forward(self, x):
        # x: (batch, channels, time)
        feats = self.tcn(x)          # (batch, feat_dim, time)
        last = feats[:, :, -1]       # features at the most recent timestep
        dpos = self.pos_head(last)   # (batch, 3)
        return dpos


def position_loss(dpos_pred, dpos_true):
    loss = torch.nn.functional.mse_loss(dpos_pred, dpos_true)
    return loss, loss.detach()
