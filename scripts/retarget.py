#!/usr/bin/env python3
"""Retarget canonical-right MANO keypoints to robot joint angles.

Each input ``.npz`` (or every ``.npz`` below an input directory) holds
trajectories of shape (T, 21, 3): wrist-local, canonical-right MANO keypoints
in metres, ordered as ``action_bench.retargeting.MANO_KEYPOINT_NAMES``.
Each output ``.npz`` mirrors its input path and holds the same names with
shape (T, n_joints), in the recipe's (and the hand layout's) joint order.
Existing outputs are skipped, so an interrupted run resumes.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from action_bench.retargeting import Retargeter, load_recipe, packaged_recipe
from action_bench.retargeting.keypoints import npz_files, read_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--hand", help="Packaged hand, e.g. allegro")
    target.add_argument("--recipe", type=Path, help="Recipe JSON for another hand")
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="Keypoint .npz files or directories")
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=None,
        help="torch.compile the objective (default: the recipe's setting on CUDA, off on CPU)",
    )
    args = parser.parse_args()
    recipe = packaged_recipe(args.hand) if args.hand else load_recipe(args.recipe)
    retargeter = Retargeter(recipe, device=args.device, compile=args.compile)
    print(f"{recipe.id}: {len(recipe.joint_names)} joints, device {args.device}, compiled={retargeter.compiled}", flush=True)

    pending = []
    for root, path in npz_files(args.input):
        destination = args.output / path.relative_to(root)
        if not destination.is_file():
            pending.append((path, destination))
    # Retarget files in chunks of about one pack so finished files are written as we go.
    started, done_frames = time.perf_counter(), 0
    while pending:
        chunk, names, trajectories = [], [], []
        while pending and sum(len(t) for t in trajectories) < recipe.optimizer.pack_frames:
            path, destination = pending.pop(0)
            arrays = read_trajectories(path, (21, 3))
            chunk.append((destination, list(arrays)))
            names += list(arrays)
            trajectories += list(arrays.values())
        results = iter(retargeter(trajectories)) if trajectories else iter(())
        errors, tips = [], []
        for destination, keys in chunk:
            joints = {}
            for key in keys:
                result = next(results)
                joints[key] = result.joints.numpy().astype(np.float32)
                errors.append(result.mean_error_m)
                tips.append(result.fingertip_error_m.flatten())
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial.npz")
            np.savez_compressed(temporary, **joints)
            temporary.replace(destination)
        frames = sum(len(t) for t in trajectories)
        done_frames += frames
        if frames:
            error, tip = torch.cat(errors), torch.cat(tips)
            print(
                f"{len(chunk)} files, {frames} frames: weighted landmark error {1000 * error.mean():.1f} mm, "
                f"fingertip p95 {1000 * tip.quantile(0.95):.1f} mm "
                f"({done_frames / (time.perf_counter() - started):.0f} frames/s overall)",
                flush=True,
            )


if __name__ == "__main__":
    main()
