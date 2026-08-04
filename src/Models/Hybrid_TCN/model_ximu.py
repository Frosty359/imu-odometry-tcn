"""
model_ximu.py
==============
XIMU_TCN's network architecture. Does NOT modify model.py -- imports and
reuses PoseTCN, pose_loss, quaternion_loss, compute_receptive_field
directly from it.

Why no new architecture: PoseTCN's forward() already produces exactly the
three things this design needs -- a velocity correction, a position
correction that gets the velocity correction concatenated in as context
(the "use the corrected velocity to inform the position correction"
cascade), and a rotation correction. The network has no notion of what
its outputs are corrections RELATIVE TO; that meaning lives entirely in
which target arrays train_ximu_tcn.py hands it. The only thing that
changes for XIMU_TCN is the baseline dpos/vel are corrected relative to
-- windowing_ximu.build_windows_ximu()'s XIMU/ZUPT estimate instead of
zero/nothing -- so reusing the same class is a design choice, not a
shortcut: building a second, architecturally-identical class here would
just be duplicated code with more chances to drift out of sync.

XIMUCorrectionTCN is PoseTCN under an explicit name for this pipeline, so
checkpoints/imports elsewhere are unambiguous about which experiment they
belong to.
"""

from model import PoseTCN, pose_loss, quaternion_loss, compute_receptive_field  # noqa: F401

XIMUCorrectionTCN = PoseTCN
