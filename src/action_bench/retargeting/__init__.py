"""Retarget canonical-right MANO keypoints to robot-hand joint angles.

Tooling for building your own Eigen basis; see docs/retargeting.md. The runtime
(``import action_bench``) never imports this package.
"""

from .fit import Retargeter, RetargetResult, retarget
from .keypoints import MANO_KEYPOINT_NAMES, mirror_left_to_right
from .recipe import RetargetRecipe, load_recipe, packaged_recipe

__all__ = [
    "MANO_KEYPOINT_NAMES",
    "RetargetRecipe",
    "RetargetResult",
    "Retargeter",
    "load_recipe",
    "mirror_left_to_right",
    "packaged_recipe",
    "retarget",
]
