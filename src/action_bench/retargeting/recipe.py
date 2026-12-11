"""Self-contained retargeting recipes: robot kinematics plus the fitting objective."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .keypoints import FINGERS, MANO_KEYPOINT_NAMES

Finger = Literal["thumb", "index", "middle", "ring", "pinky"]
Vector3 = tuple[float, float, float]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class URDFSource(_Strict):
    """Upstream URDF the embedded kinematics were extracted from."""

    repository: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    path: str = Field(min_length=1)


class Joint(_Strict):
    """One fixed or revolute URDF joint, listed root to leaf.

    ``origin`` is the row-major 4x4 parent-to-joint transform. A revolute joint
    turns by ``multiplier * q[variable] + offset`` about ``axis``; mimic joints
    share a variable with their primary joint.
    """

    name: str = Field(min_length=1)
    parent: str = Field(min_length=1)
    child: str = Field(min_length=1)
    kind: Literal["fixed", "revolute"]
    origin: tuple[float, ...] = Field(min_length=16, max_length=16)
    axis: Vector3
    variable: int
    multiplier: float
    offset: float


class Constraint(_Strict):
    """A robot link origin matched to a point at ``fraction`` of a MANO finger's arc length."""

    finger: Finger
    link: str = Field(min_length=1)
    fraction: float = Field(ge=0.0, le=1.0)


class Placement(_Strict):
    """MANO wrist frame to robot root: ``R @ (scale * p) + position``.

    ``R`` is the XYZ Euler rotation ``Rx @ Ry @ Rz``.
    """

    position_m: Vector3
    rotation_xyz_rad: Vector3
    scale: float = Field(gt=0.0)


class AnchoredFinger(_Strict):
    """Move a MANO finger chain onto the robot's chain root and match its length.

    The chain is rescaled per trajectory so its mean length equals the robot
    chain's length at q=0 (times ``target_length_factor`` and ``length_scale``),
    then optionally rotated about the robot root (robot-frame XYZ Euler angles)
    and offset (robot frame, metres).
    """

    finger: Finger
    length_scale: float | None = Field(default=None, gt=0.0, le=1.5)
    aim_rotation_xyz_rad: Vector3 | None = None
    aim_offset_m: Vector3 | None = None


class Objective(_Strict):
    """Weighted mean landmark distance + Huber joint smoothness + worst-fingertip term."""

    temporal_huber_delta_rad: float = Field(gt=0.0)
    temporal_weight: float = Field(ge=0.0)
    worst_fingertip_weight: float = Field(ge=0.0)


class Optimizer(_Strict):
    """Projected Adam from ``initial_q``; trajectories are packed into fixed-size batches."""

    iterations: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    pack_frames: int = Field(gt=0)
    max_trajectories_per_pack: int = Field(gt=0)
    torch_compile: bool
    compile_mode: Literal["default", "reduce-overhead", "max-autotune-no-cudagraphs"]


class RetargetRecipe(_Strict):
    schema_version: Literal[1]
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")
    hand_layout: str = Field(min_length=1)
    urdf: URDFSource
    root_link: str = Field(min_length=1)
    source_keypoint_names: tuple[str, ...]
    joint_names: tuple[str, ...] = Field(min_length=1)
    joint_lower: tuple[float, ...]
    joint_upper: tuple[float, ...]
    initial_q: tuple[float, ...]
    joints: tuple[Joint, ...] = Field(min_length=1)
    constraints: tuple[Constraint, ...] = Field(min_length=1)
    finger_weights: dict[Finger, float]
    placement: Placement
    anchored_fingers: tuple[AnchoredFinger, ...] = ()
    segment_fingers: tuple[Finger, ...] = ()
    knuckle_links: dict[Finger, str] = {}
    sampled_anchor_fingers: tuple[Finger, ...] = ()
    target_length_factor: float = Field(default=1.0, ge=0.8, le=1.1)
    objective: Objective
    optimizer: Optimizer

    @property
    def mapped_fingers(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.finger for item in self.constraints))

    @model_validator(mode="after")
    def _validate(self) -> RetargetRecipe:
        if self.source_keypoint_names != MANO_KEYPOINT_NAMES:
            raise ValueError("source_keypoint_names must be the 21 MANO keypoints in canonical order")
        count = len(self.joint_names)
        if len(set(self.joint_names)) != count:
            raise ValueError("joint_names must be unique")
        if not len(self.joint_lower) == len(self.joint_upper) == len(self.initial_q) == count:
            raise ValueError("joint_names, limits and initial_q must have equal lengths")
        for name, lower, upper, initial in zip(
            self.joint_names, self.joint_lower, self.joint_upper, self.initial_q, strict=True
        ):
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"joint {name!r} needs finite limits with lower < upper")
            if not lower <= initial <= upper:
                raise ValueError(f"initial_q of {name!r} lies outside its limits")

        links = {self.root_link}
        for joint in self.joints:
            if joint.parent not in links:
                raise ValueError(f"joint {joint.name!r} precedes its parent link {joint.parent!r}")
            if joint.child in links:
                raise ValueError(f"link {joint.child!r} has multiple parents")
            links.add(joint.child)
            if joint.kind == "revolute" and not 0 <= joint.variable < count:
                raise ValueError(f"joint {joint.name!r} variable is out of range")
        for variable, name in enumerate(self.joint_names):
            if not any(
                j.kind == "revolute" and j.name == name and j.variable == variable
                and j.multiplier == 1.0 and j.offset == 0.0
                for j in self.joints
            ):
                raise ValueError(f"joint {name!r} has no primary revolute joint")

        mapped = self.mapped_fingers
        if mapped != tuple(f for f in FINGERS if f in mapped):
            raise ValueError("constraints must be grouped by finger in thumb-to-pinky order")
        if set(self.finger_weights) != set(mapped) or any(
            not math.isfinite(w) or w <= 0.0 for w in self.finger_weights.values()
        ):
            raise ValueError("finger_weights must give a positive weight for each constrained finger")
        constraint_links = [item.link for item in self.constraints]
        if len(set(constraint_links)) != len(constraint_links) or not set(constraint_links) <= links:
            raise ValueError("constraint links must be unique links of the kinematic tree")
        for finger in mapped:
            fractions = [c.fraction for c in self.constraints if c.finger == finger]
            if len(fractions) < 2 or fractions[0] != 0.0 or fractions[-1] != 1.0 or any(
                a >= b for a, b in zip(fractions, fractions[1:])
            ):
                raise ValueError(f"{finger} constraint fractions must increase from 0 to 1")
        for name, subset in (
            ("anchored_fingers", [item.finger for item in self.anchored_fingers]),
            ("segment_fingers", self.segment_fingers),
            ("sampled_anchor_fingers", self.sampled_anchor_fingers),
            ("knuckle_links", list(self.knuckle_links)),
        ):
            if not set(subset) <= set(mapped) or len(set(subset)) != len(subset):
                raise ValueError(f"{name} must name distinct constrained fingers")
        if not set(self.sampled_anchor_fingers) <= set(self.segment_fingers):
            raise ValueError("sampled_anchor_fingers must be segment_fingers")
        for finger, link in self.knuckle_links.items():
            chain = [c.link for c in self.constraints if c.finger == finger]
            if finger not in self.segment_fingers or link not in chain[:-1]:
                raise ValueError(f"knuckle link {link!r} must be a non-tip {finger} segment link")
        return self


def load_recipe(path: str | Path) -> RetargetRecipe:
    """Load a recipe JSON file."""
    return RetargetRecipe.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def packaged_recipe(hand: str) -> RetargetRecipe:
    """Load the recipe shipped for a packaged hand (``assets/{hand}/retarget.json``)."""
    resource = files("action_bench").joinpath("assets", hand, "retarget.json")
    if not resource.is_file():
        raise ValueError(f"no packaged retargeting recipe for hand {hand!r}")
    return RetargetRecipe.model_validate(json.loads(resource.read_text(encoding="utf-8")))
