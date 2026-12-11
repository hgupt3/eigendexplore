"""MANO model loading and canonical keypoints (needs the ``retarget`` extra).

Download the MANO model files (``MANO_RIGHT.pkl``, ``MANO_LEFT.pkl``) yourself
from https://mano.is.tue.mpg.de; their license does not allow redistribution.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

from .keypoints import mirror_left_to_right

# MANO joint order (16 joints, then fingertip vertices thumb, index, middle,
# ring, pinky) -> MANO_KEYPOINT_NAMES order.
MANO_FINGERTIP_VERTICES = (744, 320, 443, 554, 671)
MANO_TO_KEYPOINTS = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)


class _ChumpyArray:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _Unpickler(pickle.Unpickler):
    # The official pickles store a few arrays as chumpy objects. Read their
    # state directly so chumpy itself is not needed.
    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return _ChumpyArray
        return super().find_class(module, name)


def _plain(value):
    if isinstance(value, _ChumpyArray):
        if "idxs" in value.__dict__:  # chumpy Select
            return _plain(value.a).ravel()[value.idxs].reshape(value.preferred_shape)
        return np.asarray(value.x)
    return value


def mano_layer(model_dir: str | Path, side: str, device: str | torch.device = "cpu"):
    """Build a smplx MANO layer with full 45-D axis-angle pose and a flat mean hand."""
    from smplx import MANO
    from smplx.utils import Struct

    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    path = Path(model_dir) / f"MANO_{side.upper()}.pkl"
    with path.open("rb") as stream:
        payload = _Unpickler(stream, encoding="latin1").load()
    layer = MANO(
        str(path),
        data_struct=Struct(**{key: _plain(value) for key, value in payload.items()}),
        is_rhand=side == "right",
        use_pca=False,
        flat_hand_mean=True,
    )
    layer.eval().to(device)
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
    return layer


def mano_keypoints(layer, hand_pose, betas, global_orient=None) -> torch.Tensor:
    """MANO joints + fingertips in MANO_KEYPOINT_NAMES order, relative to the wrist.

    ``hand_pose`` (N, 45) and ``betas`` (N, 10) or (1, 10). Without
    ``global_orient`` the result is in the MANO model frame.
    """
    count = len(hand_pose)
    zeros = hand_pose.new_zeros((count, 3))
    betas = betas.expand(count, -1) if len(betas) == 1 else betas
    output = layer(
        global_orient=zeros if global_orient is None else global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=zeros,
    )
    joints = output.joints
    if joints.shape[1] == 16:
        tips = torch.tensor(MANO_FINGERTIP_VERTICES, device=joints.device)
        joints = torch.cat((joints, output.vertices.index_select(1, tips)), dim=1)
    joints = joints.index_select(1, torch.tensor(MANO_TO_KEYPOINTS, device=joints.device))
    return joints - joints[:, :1]


def canonical_keypoints(layer, hand_pose, betas, side: str) -> torch.Tensor:
    """Wrist-local canonical-right keypoints; left hands are mirrored."""
    keypoints = mano_keypoints(layer, hand_pose, betas)
    keypoints = mirror_left_to_right(keypoints) if side == "left" else keypoints
    keypoints[:, 0] = 0.0
    return keypoints
