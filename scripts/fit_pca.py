#!/usr/bin/env python3
"""Fit an Eigen basis (posture PCA) from retargeted joint trajectories.

All frames of all inputs are pooled with equal weight: no dataset weighting and
no train/validation split. Inputs are canonical-right ``.npz`` files (or
directories of them) written by scripts/retarget.py, with arrays of shape
(T, n_joints) in the hand layout's joint order, in radians.

The output directory has the packaged format (``manifest.yaml`` +
``pca.safetensors``, schema 4) and serves both hands: left-hand use goes
through the layout's signed joint permutation. Components are full rank;
choose k when loading. Coefficient bounds are the 1st and 99th percentiles.
"""

import argparse
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file

from action_bench.artifacts import PCAArtifact, PCAArtifactManifest, PCADeploymentLayout, PCAFitConfig, PCAFitSummary
from action_bench.hands import load_hand_layout
from action_bench.retargeting.keypoints import npz_files, read_trajectories


def quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    """Per-column quantile at rank q*N - 0.5 (midpoint rule), by sorting.

    torch.quantile refuses inputs above 2**24 elements.
    """
    count = len(values)
    rank = min(max(q * count - 0.5, 0.0), count - 1.0)
    low, fraction = math.floor(rank), rank - math.floor(rank)
    high = min(low + 1, count - 1)
    result = []
    for column in values.T:
        ordered = torch.sort(column).values
        result.append(ordered[low] + fraction * (ordered[high] - ordered[low]))
    return torch.stack(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand", required=True, help="Hand family with {hand}_left/{hand}_right layouts")
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="Joint .npz files or directories")
    parser.add_argument("--output", required=True, type=Path, help="New artifact directory")
    parser.add_argument("--id", help="Artifact id (default: {hand}_custom_pca)")
    parser.add_argument("--dataset", default="custom", help="Dataset name recorded in the manifest")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    right, left = load_hand_layout(f"{args.hand}_right"), load_hand_layout(f"{args.hand}_left")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"{args.output} is not empty")

    files = npz_files(args.input)
    parts = [array for _, path in files for array in read_trajectories(path, (right.joint_count,)).values()]
    if sum(len(part) for part in parts) < 2:
        raise ValueError("need at least two frames")
    joints = torch.from_numpy(np.concatenate(parts)).to(args.device, torch.float64)
    mean = joints.mean(dim=0)
    centered = joints - mean
    covariance = centered.T @ centered / len(joints)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True, stable=True)
    variances = eigenvalues[order].clamp_min(0.0)
    components = eigenvectors[:, order].T
    # Sign convention: each component's largest-magnitude entry is positive.
    pivot = components.gather(1, components.abs().argmax(dim=1, keepdim=True))
    components = components * torch.where(pivot < 0.0, -1.0, 1.0)
    coefficients = centered @ components.T
    lower_q, upper_q = 0.01, 0.99
    tensors = {
        "mean": mean,
        "components": components,
        "coefficient_low": quantile(coefficients, lower_q).clamp_max(0.0),
        "coefficient_high": quantile(coefficients, upper_q).clamp_min(0.0),
        "component_std": variances.sqrt(),
        "explained_variance": variances / variances.sum(),
    }
    tensors = {name: value.to("cpu", torch.float32).contiguous() for name, value in tensors.items()}

    try:
        producer = f"action-bench {version('action-bench')} fit_pca"
    except PackageNotFoundError:
        producer = "action-bench fit_pca"
    sources = tuple(dict.fromkeys(path.name for path in args.input))
    manifest = PCAArtifactManifest(
        schema_version=4,
        id=args.id or f"{args.hand}_custom_pca",
        kind="pca",
        producer_revision=producer,
        construction="mirrored_pair",
        canonical_hand_layout=right.id,
        deployment_layouts=tuple(
            PCADeploymentLayout(hand_layout=layout.id, joint_names=layout.joint_names, joint_signs=layout.joint_signs)
            for layout in (left, right)
        ),
        dataset=args.dataset,
        source_corpora=sources,
        source_validation_protocols=("none",) * len(sources),
        joint_names=right.joint_names,
        joint_lower=right.joint_lower,
        joint_upper=right.joint_upper,
        component_count=right.joint_count,
        fit=PCAFitConfig(
            split="all", split_protocol="none", objective="posture_covariance", measure="frame",
            weighting="equal_frame", lower_quantile=lower_q, upper_quantile=upper_q,
        ),
        fit_summary=PCAFitSummary(
            source_trajectory_count=len(parts), source_frame_count=len(joints), source_sequence_count=len(files),
            fit_trajectory_count=len(parts), fit_frame_count=len(joints), fit_source_sequence_count=len(files),
        ),
        payload="pca.safetensors",
    )
    artifact = PCAArtifact(manifest=manifest, **tensors)
    for layout in (left, right):
        artifact.validate(hand_layout=layout)
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output / manifest.payload)
    (args.output / "manifest.yaml").write_text(
        yaml.safe_dump(manifest.model_dump(mode="json", exclude_none=True), sort_keys=False), encoding="utf-8"
    )
    cumulative = torch.cumsum(tensors["explained_variance"], 0)
    k90 = int(torch.searchsorted(cumulative, torch.tensor(0.9))) + 1
    print(f"{manifest.id}: {len(joints)} frames, {len(parts)} trajectories; 90% variance at k={k90}")


if __name__ == "__main__":
    main()
