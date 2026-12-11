"""Fit robot finger joints to canonical-right MANO keypoints.

Each frame's robot link origins are matched to points sampled along the MANO
finger chains, placed in the robot root frame by the recipe. Joints are found
by projected Adam (clamped to limits) with a Huber penalty on frame-to-frame
joint changes. Many trajectories are packed into one fixed-size batch and the
objective can be compiled with ``torch.compile``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .keypoints import FINGER_CHAINS
from .recipe import RetargetRecipe


@dataclass(frozen=True)
class RetargetResult:
    """One trajectory: joints (T, n_joints) in recipe order, per-frame errors in metres."""

    joints: torch.Tensor
    mean_error_m: torch.Tensor
    fingertip_error_m: torch.Tensor


def xyz_rotation(angles, *, device, dtype) -> torch.Tensor:
    """XYZ Euler rotation ``Rx @ Ry @ Rz`` (the Three.js convention)."""
    x, y, z = angles
    sx, cx, sy, cy, sz, cz = math.sin(x), math.cos(x), math.sin(y), math.cos(y), math.sin(z), math.cos(z)
    return torch.tensor(
        (
            (cy * cz, -cy * sz, sy),
            (cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy),
            (sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy),
        ),
        device=device,
        dtype=dtype,
    )


class Kinematics:
    """Differentiable forward kinematics of the recipe's constraint links."""

    def __init__(self, recipe: RetargetRecipe, *, device: torch.device, dtype: torch.dtype) -> None:
        frame = {recipe.root_link: -1}
        self.parents, self.origins, self.axes, self.moving = [], [], [], []
        self.variables, self.multipliers, self.offsets = [], [], []
        for index, joint in enumerate(recipe.joints):
            self.parents.append(frame[joint.parent])
            frame[joint.child] = index
            self.origins.append(torch.tensor(joint.origin, device=device, dtype=dtype).reshape(4, 4))
            axis = torch.tensor(joint.axis, device=device, dtype=dtype)
            self.axes.append(axis / torch.linalg.vector_norm(axis) if joint.kind == "revolute" else axis)
            self.moving.append(joint.kind == "revolute")
            self.variables.append(joint.variable)
            self.multipliers.append(joint.multiplier)
            self.offsets.append(joint.offset)
        self.constraint_frames = [frame[item.link] for item in recipe.constraints]
        self.dof = len(recipe.joint_names)
        self.identity3 = torch.eye(3, device=device, dtype=dtype)
        self.zero_column = torch.zeros(1, 3, 1, device=device, dtype=dtype)
        self.bottom_row = torch.tensor((0.0, 0.0, 0.0, 1.0), device=device, dtype=dtype).reshape(1, 1, 4)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        """(B, dof) joints -> (B, n_constraints, 3) link origins in the robot root frame."""
        batch = q.shape[0]
        identity4 = torch.eye(4, device=q.device, dtype=q.dtype).expand(batch, -1, -1)
        transforms: list[torch.Tensor] = []
        for parent, origin, axis, moving, variable, multiplier, offset in zip(
            self.parents, self.origins, self.axes, self.moving,
            self.variables, self.multipliers, self.offsets,
        ):
            local = origin.expand(batch, -1, -1)
            if moving:
                rotation = _axis_angle(axis, q[:, variable] * multiplier + offset, self.identity3)
                upper = torch.cat((rotation, self.zero_column.expand(batch, -1, -1)), dim=-1)
                local = local @ torch.cat((upper, self.bottom_row.expand(batch, -1, -1)), dim=-2)
            transforms.append((identity4 if parent < 0 else transforms[parent]) @ local)
        root = torch.zeros(batch, 3, device=q.device, dtype=q.dtype)
        return torch.stack(
            [root if index < 0 else transforms[index][:, :3, 3] for index in self.constraint_frames], dim=1
        )


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor, identity3: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.unbind()
    zero = torch.zeros((), device=axis.device, dtype=axis.dtype)
    skew = torch.stack((torch.stack((zero, -z, y)), torch.stack((z, zero, -x)), torch.stack((-y, x, zero))))
    sine = torch.sin(angle)[:, None, None]
    cosine = torch.cos(angle)[:, None, None]
    return identity3[None] + sine * skew[None] + (1.0 - cosine) * (skew @ skew)[None]


class Retargeter:
    """Retarget canonical-right MANO keypoint trajectories with one recipe."""

    def __init__(
        self,
        recipe: RetargetRecipe,
        *,
        device: str | torch.device = "cpu",
        compile: bool | None = None,
    ) -> None:
        """``compile=None`` follows the recipe on CUDA and runs eagerly on CPU."""
        self.recipe = recipe
        self.device = torch.device(device)
        self.dtype = dtype = torch.float32
        kwargs = dict(device=self.device, dtype=dtype)
        self.kinematics = Kinematics(recipe, **kwargs)
        self.lower = torch.tensor(recipe.joint_lower, **kwargs)
        self.upper = torch.tensor(recipe.joint_upper, **kwargs)
        self.initial_q = torch.tensor(recipe.initial_q, **kwargs)
        self.rotation = xyz_rotation(recipe.placement.rotation_xyz_rad, **kwargs)
        self.translation = torch.tensor(recipe.placement.position_m, **kwargs)
        constraints = recipe.constraints
        self.chain_indices = torch.tensor([FINGER_CHAINS[c.finger] for c in constraints], device=self.device)
        self.fractions = torch.tensor([c.fraction for c in constraints], **kwargs)
        self.tip_indices = torch.tensor([i for i, c in enumerate(constraints) if c.fraction == 1.0], device=self.device)

        # Each finger's constraint weights sum to its finger weight. Constraints
        # proximal to a knuckle link are dropped and the finger is rebalanced.
        zero_points = self.kinematics(torch.zeros(1, self.kinematics.dof, **kwargs))[0]
        self.zero_points = zero_points
        weights = [0.0] * len(constraints)
        self.segments = []
        for finger in recipe.mapped_fingers:
            indices = [i for i, c in enumerate(constraints) if c.finger == finger]
            if finger in recipe.knuckle_links:
                links = [constraints[i].link for i in indices]
                indices = indices[links.index(recipe.knuckle_links[finger]):]
            for i in indices:
                weights[i] = recipe.finger_weights[finger] / len(indices)
            if finger in recipe.segment_fingers:
                index = torch.tensor(indices, device=self.device)
                points = zero_points.index_select(0, index)
                lengths = torch.linalg.vector_norm(points[1:] - points[:-1], dim=-1)
                if len(indices) < 2 or not bool(torch.all(lengths > 1.0e-9)):
                    raise ValueError(f"{finger} segment chain is degenerate")
                anchor = None if finger in recipe.sampled_anchor_fingers else points[0]
                self.segments.append((index, anchor, lengths * recipe.target_length_factor))
        self.weights = torch.tensor(weights, **kwargs)

        objective = recipe.objective
        self.huber_delta = objective.temporal_huber_delta_rad
        self.temporal_weight = objective.temporal_weight
        self.worst_tip_weight = objective.worst_fingertip_weight
        use_compile = (recipe.optimizer.torch_compile and self.device.type == "cuda") if compile is None else compile
        self._objective = self._objective_eager
        self.compiled = use_compile
        if use_compile:
            # Every pack is padded to pack_frames, so one static graph serves all packs.
            mode = recipe.optimizer.compile_mode
            if self.device.type != "cuda" and mode == "reduce-overhead":
                mode = "default"  # CUDA graphs need CUDA
            self._objective = torch.compile(self._objective_eager, fullgraph=True, dynamic=False, mode=mode)

    # Source keypoints -> robot-frame targets -------------------------------------------------

    def anchor_fingers(self, mano: torch.Tensor) -> torch.Tensor:
        """Apply the recipe's anchored-finger transforms to one (T, 21, 3) trajectory."""
        recipe = self.recipe
        if not recipe.anchored_fingers:
            return mano
        mano = mano.clone()
        rotation, scale = self.rotation, recipe.placement.scale
        for item in recipe.anchored_fingers:
            chain_index = torch.tensor(FINGER_CHAINS[item.finger], device=mano.device)
            chain = mano.index_select(1, chain_index)
            robot = self.zero_points[[i for i, c in enumerate(recipe.constraints) if c.finger == item.finger]]
            robot_length = torch.sum(torch.linalg.vector_norm(robot[1:] - robot[:-1], dim=-1))
            mano_length = torch.mean(torch.sum(torch.linalg.vector_norm(chain[:, 1:] - chain[:, :-1], dim=-1), dim=-1))
            if float(mano_length) <= 1.0e-9:
                raise ValueError(f"MANO {item.finger} chain is degenerate")
            factor = robot_length * recipe.target_length_factor / (scale * mano_length)
            if item.length_scale is not None:
                factor = factor * item.length_scale
            root = mano[:, :1] + (rotation.T @ (robot[0] - self.translation) / scale)[None, None]
            shape = factor * (chain - chain[:, :1])
            if item.aim_rotation_xyz_rad is None and item.aim_offset_m is None:
                mano[:, chain_index] = root + shape
                continue
            aim = xyz_rotation(item.aim_rotation_xyz_rad or (0.0, 0.0, 0.0), device=mano.device, dtype=mano.dtype)
            offset = torch.tensor(item.aim_offset_m or (0.0, 0.0, 0.0), device=mano.device, dtype=mano.dtype)
            # Robot-frame aim, conjugated into the MANO frame.
            mano[:, chain_index] = root + shape @ (rotation.T @ aim @ rotation).T + (rotation.T @ offset) / scale
        return mano

    def targets(self, mano: torch.Tensor) -> torch.Tensor:
        """(N, 21, 3) keypoints -> (N, n_constraints, 3) robot-frame link targets."""
        chains = mano[:, self.chain_indices]
        lengths = torch.linalg.vector_norm(chains[:, :, 1:] - chains[:, :, :-1], dim=-1)
        totals = torch.sum(lengths, dim=-1)
        if bool(torch.any(totals <= 1.0e-9)):
            raise ValueError("a MANO finger chain has zero length")
        cumulative = torch.cumsum(lengths, dim=-1)
        wanted = self.fractions[None] * totals
        segment = torch.sum(wanted[:, :, None] > cumulative, dim=-1).clamp(max=2)
        gather = segment[:, :, None, None].expand(-1, -1, 1, 3)
        starts = torch.gather(chains[:, :, :-1], 2, gather).squeeze(2)
        ends = torch.gather(chains[:, :, 1:], 2, gather).squeeze(2)
        before = torch.cat((torch.zeros_like(cumulative[:, :, :1]), cumulative[:, :, :-1]), dim=-1)
        segment_length = torch.gather(lengths, 2, segment[:, :, None]).squeeze(2)
        traversed = torch.gather(before, 2, segment[:, :, None]).squeeze(2)
        alpha = torch.where(
            segment_length > 1.0e-9, (wanted - traversed) / segment_length, torch.zeros_like(wanted)
        ).clamp(0.0, 1.0)
        sampled = starts + alpha[:, :, None] * (ends - starts)
        local = self.recipe.placement.scale * (sampled - mano[:, :1])
        targets = (self.rotation @ local.transpose(-1, -2)).transpose(-1, -2) + self.translation
        if self.segments:
            # Keep the sampled directions but rebuild the chain with robot link lengths.
            targets = targets.clone()
            for index, anchor, link_lengths in self.segments:
                chain = targets.index_select(1, index)
                directions = chain[:, 1:] - chain[:, :-1]
                directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(1.0e-9)
                points = [chain[:, 0] if anchor is None else anchor.expand(len(targets), 3)]
                for k in range(directions.shape[1]):
                    points.append(points[-1] + link_lengths[k] * directions[:, k])
                targets[:, index] = torch.stack(points, dim=1)
        return targets

    # Optimization ----------------------------------------------------------------------------

    def _objective_eager(self, q, target, frame_mask, edge_previous, edge_next, edge_mask):
        error = torch.linalg.vector_norm(self.kinematics(q) - target, dim=-1)
        frames = torch.sum(frame_mask)
        frame_error = torch.sum(error * self.weights, dim=-1) / torch.sum(self.weights).clamp_min(1.0e-12)
        spatial = torch.sum(frame_error * frame_mask) / frames
        worst_tip = torch.sum(torch.amax(error.index_select(1, self.tip_indices), dim=-1) * frame_mask) / frames
        delta = q[edge_next] - q[edge_previous]
        absolute = torch.abs(delta)
        huber = torch.where(
            absolute <= self.huber_delta, 0.5 * delta * delta, self.huber_delta * (absolute - 0.5 * self.huber_delta)
        ).mean(dim=-1)
        edges = torch.sum(edge_mask)
        temporal = torch.where(edges > 0.0, torch.sum(huber * edge_mask) / edges.clamp_min(1.0), torch.zeros_like(edges))
        return spatial + self.temporal_weight * temporal + self.worst_tip_weight * worst_tip

    def fit_pack(self, trajectories: list[torch.Tensor], *, capacity: int | None = None) -> list[RetargetResult]:
        """Fit trajectories jointly in one batch of ``capacity`` frames (padding is masked)."""
        lengths = [len(item) for item in trajectories]
        frames = sum(lengths)
        capacity = frames if capacity is None else capacity
        if capacity < frames:
            raise ValueError(f"pack capacity {capacity} cannot hold {frames} frames")
        mano = torch.cat([self.anchor_fingers(item) for item in trajectories])
        kwargs = dict(device=self.device, dtype=self.dtype)
        target = torch.zeros(capacity, len(self.recipe.constraints), 3, **kwargs)
        target[:frames] = self.targets(mano)
        frame_mask = torch.zeros(capacity, **kwargs)
        frame_mask[:frames] = 1.0
        # Temporal edges join consecutive frames inside each trajectory.
        last = torch.zeros(frames, dtype=torch.bool, device=self.device)
        last[torch.tensor(lengths, device=self.device).cumsum(0) - 1] = True
        previous = torch.nonzero(~last).flatten()
        edge_previous = torch.zeros(capacity, dtype=torch.int64, device=self.device)
        edge_next = torch.zeros_like(edge_previous)
        edge_mask = torch.zeros(capacity, **kwargs)
        edge_previous[: len(previous)] = previous
        edge_next[: len(previous)] = previous + 1
        edge_mask[: len(previous)] = 1.0

        q = torch.nn.Parameter(self.initial_q.expand(capacity, -1).clone())
        optimizer = torch.optim.Adam((q,), lr=self.recipe.optimizer.learning_rate)
        cuda_graphs = self.compiled and self.device.type == "cuda"
        for _ in range(self.recipe.optimizer.iterations):
            optimizer.zero_grad(set_to_none=True)
            if cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            self._objective(q, target, frame_mask, edge_previous, edge_next, edge_mask).backward()
            optimizer.step()
            with torch.no_grad():
                q.clamp_(self.lower, self.upper)

        with torch.no_grad():
            joints = q[:frames].detach()
            error = torch.linalg.vector_norm(self.kinematics(joints) - target[:frames], dim=-1)
            mean_error = torch.sum(error * self.weights, dim=-1) / torch.sum(self.weights)
            tip_error = error.index_select(1, self.tip_indices)
        results, begin = [], 0
        for length in lengths:
            end = begin + length
            results.append(RetargetResult(joints[begin:end].cpu(), mean_error[begin:end].cpu(), tip_error[begin:end].cpu()))
            begin = end
        return results

    def packs(self, lengths: list[int]) -> list[list[int]]:
        """Group trajectory indices, in order, into packs within the recipe limits."""
        limit_frames = self.recipe.optimizer.pack_frames
        limit_count = self.recipe.optimizer.max_trajectories_per_pack
        packs, current, frames = [], [], 0
        for index, length in enumerate(lengths):
            if length > limit_frames:
                raise ValueError(f"trajectory {index} has {length} frames; split it below pack_frames={limit_frames}")
            if current and (frames + length > limit_frames or len(current) >= limit_count):
                packs.append(current)
                current, frames = [], 0
            current.append(index)
            frames += length
        if current:
            packs.append(current)
        return packs

    def __call__(self, trajectories, *, progress=None) -> list[RetargetResult]:
        """Retarget a sequence of (T, 21, 3) canonical-right keypoint arrays or tensors."""
        prepared = []
        for item in trajectories:
            value = torch.as_tensor(item).to(device=self.device, dtype=self.dtype)
            if value.ndim != 3 or value.shape[1:] != (21, 3) or len(value) == 0:
                raise ValueError(f"keypoint trajectories must have shape (T, 21, 3), got {tuple(value.shape)}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("keypoints contain nonfinite values")
            prepared.append(value)
        packs = self.packs([len(item) for item in prepared])
        results: list[RetargetResult | None] = [None] * len(prepared)
        for number, pack in enumerate(packs):
            # Compiled objectives keep one static shape; eager packs are not padded.
            capacity = self.recipe.optimizer.pack_frames if self.compiled else None
            for index, result in zip(pack, self.fit_pack([prepared[i] for i in pack], capacity=capacity)):
                results[index] = result
            if progress is not None:
                progress(number + 1, len(packs), sum(len(prepared[i]) for i in pack))
        return results


def retarget(recipe: RetargetRecipe, trajectories, *, device="cpu", compile: bool | None = None) -> list[RetargetResult]:
    """Convenience wrapper: ``Retargeter(recipe, ...)(trajectories)``."""
    return Retargeter(recipe, device=device, compile=compile)(trajectories)
