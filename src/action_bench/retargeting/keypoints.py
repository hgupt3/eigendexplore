"""MANO keypoint convention shared by the retargeter and the data converters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MANO_KEYPOINT_NAMES = (
    "wrist",
    "thumb_proximal",
    "thumb_intermediate",
    "thumb_distal",
    "thumb_tip",
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "index_tip",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "middle_tip",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "ring_tip",
    "pinky_proximal",
    "pinky_intermediate",
    "pinky_distal",
    "pinky_tip",
)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Keypoint indices of each finger's proximal-to-tip chain.
FINGER_CHAINS = {finger: tuple(range(1 + 4 * i, 5 + 4 * i)) for i, finger in enumerate(FINGERS)}


def mirror_left_to_right(keypoints):
    """Reflect wrist-local left-hand MANO keypoints into canonical right.

    Input is in the left MANO model frame with the global wrist rotation removed
    (wrist at the origin). Negating local x gives the equivalent right hand.
    Works on NumPy arrays and torch tensors of shape (..., 21, 3).
    """
    mirrored = keypoints.copy() if isinstance(keypoints, np.ndarray) else keypoints.clone()
    mirrored[..., 0] = -mirrored[..., 0]
    return mirrored


def npz_files(paths) -> list[tuple[Path, Path]]:
    """Expand files and directories into (root, file) pairs of ``.npz`` files."""
    found = []
    for item in map(Path, paths):
        if item.is_dir():
            found.extend((item, path) for path in sorted(item.rglob("*.npz")))
        elif item.is_file():
            found.append((item.parent, item))
        else:
            raise FileNotFoundError(item)
    if not found:
        raise ValueError("no .npz inputs found")
    return found


def read_trajectories(path: Path, trailing_shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Read one ``.npz`` whose arrays are trajectories of shape (T, *trailing_shape)."""
    with np.load(path, allow_pickle=False) as payload:
        result = {name: payload[name] for name in payload.files}
    for name, value in result.items():
        if value.ndim != 1 + len(trailing_shape) or value.shape[1:] != trailing_shape or len(value) == 0:
            raise ValueError(f"{path}:{name} must have shape (T, {', '.join(map(str, trailing_shape))}), got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"{path}:{name} contains nonfinite values")
    return result
