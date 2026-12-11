#!/usr/bin/env python3
"""Fit MANO to EgoSuite wrist-frame landmarks and write retargeter input.

EgoSuite has no MANO parameters. For each episode and side this fits a MANO
pose per frame and one shape, treating overall hand size as a per-frame scale.
Keypoints are then rebuilt from the fit in the MANO frame; left hands are
mirrored into canonical right.

Input is the output of scripts/egosuite_landmarks.py. Each episode becomes
``{output}/{same relative path}.npz`` holding one (T, 21, 3) array per side and
contiguous 6 Hz segment (``left_000``, ``right_000``, ...), ready for
scripts/retarget.py. Per-episode fit errors are printed as JSON lines.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from action_bench.retargeting.mano import canonical_keypoints, mano_keypoints, mano_layer

SIDES = ("left", "right")
# Fixed rotation from the MANO model frame to the EgoSuite wrist frame
# (w, x, y, z), estimated once from a pilot set; the fit refines it per frame.
BASE_QUATERNION_WXYZ = {
    "left": (0.7113166846731117, 0.7025476471609938, -0.020197592128821995, -0.006887296015333769),
    "right": (0.0068585027111517935, 0.020091455448303812, -0.7024388717096381, -0.7114273862242165),
}


def initial_alignment(layer, target: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotate targets into the MANO frame; initialize the per-frame residual rotation."""
    device = next(layer.parameters()).device
    with torch.inference_mode():
        rest = mano_keypoints(layer, torch.zeros(1, 45, device=device), torch.zeros(1, 10, device=device))[0]
    anchors = [5, 9, 13, 17]  # finger knuckles
    covariance = np.einsum("ji,njk->nik", rest.cpu().numpy()[anchors], target[:, anchors])
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    reflected = np.linalg.det(rotation) < 0.0
    u[reflected, :, -1] *= -1.0
    rotation[reflected] = u[reflected] @ vt[reflected]
    base = Rotation.from_quat(np.asarray(BASE_QUATERNION_WXYZ[side])[[1, 2, 3, 0]])
    residual = (base.inv() * Rotation.from_matrix(np.swapaxes(rotation, 1, 2))).as_rotvec()
    aligned = np.einsum("nkj,ji->nki", target, base.as_matrix())
    return residual.astype(np.float32), aligned.astype(np.float32)


def fit_side(layer, target: np.ndarray, ticks: np.ndarray, groups: np.ndarray, side: str, iterations: int):
    """Fit poses (N, 45), one shape per group, and residual wrist rotations."""
    device = next(layer.parameters()).device
    residual0, aligned = initial_alignment(layer, target, side)
    target = torch.from_numpy(aligned).to(device)
    ticks = torch.from_numpy(ticks).to(device)
    groups = torch.from_numpy(groups).to(device)
    pose = torch.nn.Parameter(torch.zeros(len(target), 45, device=device))
    residual = torch.nn.Parameter(torch.from_numpy(residual0).to(device))
    beta = torch.nn.Parameter(torch.zeros(int(groups.max()) + 1, 10, device=device))
    optimizer = torch.optim.Adam(
        [{"params": [pose], "lr": 0.035}, {"params": [residual], "lr": 0.008}, {"params": [beta], "lr": 0.006}]
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=(220, 300), gamma=0.3)
    contiguous = torch.nonzero((torch.diff(ticks) == 1) & (groups[1:] == groups[:-1])).flatten()

    def scaled_error(scale_model: bool):
        fingers = mano_keypoints(layer, pose, beta[groups], residual)[:, 1:]
        observed = target[:, 1:]
        # Per-frame size ratio MANO / observed, solved in closed form.
        scale = (fingers * observed).sum(dim=(1, 2)) / observed.square().sum(dim=(1, 2)).clamp_min(1.0e-10)
        scale = scale.clamp(0.25, 5.0)[:, None, None]
        difference = fingers / scale - observed if scale_model else fingers - scale * observed
        return torch.linalg.vector_norm(difference, dim=-1)

    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        distance = scaled_error(False)
        loss = torch.nn.functional.smooth_l1_loss(distance, torch.zeros_like(distance), beta=0.004)
        loss = loss + 2.0e-5 * pose.square().mean() + 1.5e-4 * beta.square().mean() + 1.0e-5 * residual.square().mean()
        if len(contiguous):
            loss = loss + 2.0e-5 * (pose[contiguous + 1] - pose[contiguous]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_((pose, residual, beta), 10.0)
        optimizer.step()
        scheduler.step()
    with torch.inference_mode():
        error = scaled_error(True)  # metres in the observed hand's size
        keypoints = canonical_keypoints(layer, pose, beta[groups], side)
    return keypoints.cpu().numpy(), error.cpu().numpy()


def segments(ticks: np.ndarray) -> list[slice]:
    starts = [0, *(np.flatnonzero(np.diff(ticks) != 1) + 1), len(ticks)]
    return [slice(a, b) for a, b in zip(starts[:-1], starts[1:])]


def fit_pack(paths: list[Path], layers, iterations: int) -> list[tuple[dict, dict]]:
    episodes = [dict(np.load(path)) for path in paths]
    outputs = [({}, {}) for _ in episodes]
    for side in SIDES:
        lengths = np.array([len(episode[f"{side}_ticks"]) for episode in episodes])
        if lengths.sum() == 0:
            continue
        present = np.flatnonzero(lengths)
        keypoints, error = fit_side(
            layers[side],
            np.concatenate([episodes[i][f"{side}_keypoints"] for i in present]),
            np.concatenate([episodes[i][f"{side}_ticks"] for i in present]),
            np.repeat(np.arange(len(present)), lengths[present]),
            side,
            iterations,
        )
        offsets = np.r_[0, np.cumsum(lengths[present])]
        for group, index in enumerate(present):
            begin, end = offsets[group], offsets[group + 1]
            arrays, report = outputs[index]
            for number, part in enumerate(segments(episodes[index][f"{side}_ticks"])):
                arrays[f"{side}_{number:03d}"] = keypoints[begin:end][part]
            report[f"{side}_poses"] = int(end - begin)
            report[f"{side}_mean_error_mm"] = round(1000 * float(error[begin:end].mean()), 2)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--landmarks", type=Path, required=True, help="Output of egosuite_landmarks.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mano-model", type=Path, required=True, help="Directory with MANO_LEFT.pkl and MANO_RIGHT.pkl")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--iterations", type=int, default=350)
    parser.add_argument("--episodes-per-pack", type=int, default=8)
    parser.add_argument("--max-poses-per-pack", type=int, default=4500, help="Per side")
    args = parser.parse_args()
    layers = {side: mano_layer(args.mano_model, side, args.device) for side in SIDES}
    pending = [p for p in sorted(args.landmarks.rglob("*.npz")) if not (args.output / p.relative_to(args.landmarks)).is_file()]
    packs, current, poses = [], [], 0
    for path in pending:
        with np.load(path) as episode:
            count = max(len(episode[f"{side}_ticks"]) for side in SIDES)
        if current and (len(current) >= args.episodes_per_pack or poses + count > args.max_poses_per_pack):
            packs.append(current)
            current, poses = [], 0
        current.append(path)
        poses += count
    packs += [current] if current else []
    for pack in packs:
        for path, (arrays, report) in zip(pack, fit_pack(pack, layers, args.iterations)):
            destination = args.output / path.relative_to(args.landmarks)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial.npz")
            np.savez_compressed(temporary, **arrays)
            temporary.replace(destination)
            print(json.dumps({"episode": str(path.relative_to(args.landmarks)), **report}), flush=True)


if __name__ == "__main__":
    main()
