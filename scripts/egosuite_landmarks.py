#!/usr/bin/env python3
"""Extract EgoSuite hand landmarks in the wrist frame, resampled to 6 Hz.

Reads every hand-pose episode below --input, in either EgoSuite-Open100K format:

- MCAP: ``*.mcap`` files, as in the EgoStandard and EgoPro buckets and EgoDemo's
  ``{variant}/mcap/``. Only the hand-pose and bad-frame channels are decoded.
- LeRobot v3: EgoDemo's ``{variant}/lerobot/{task}/{episode}/`` directories.

Writes ``{output}/{episode path below --input}.npz`` with ``{side}_keypoints``
(N, 21, 3) and ``{side}_ticks`` (N,) 6 Hz tick indices. Finished episodes are
skipped, so an interrupted run resumes. Next step: scripts/egosuite_mano.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
FPS = 6.0
BAD_FRAME_TOPIC = "/annotation/bad_frame/pose/hand"


def read_lerobot(base: Path) -> dict | None:
    """Per side: seconds (N,), positions (N, 21, 3), wrist quaternion (N, 4) wxyz, bad (N,)."""
    parquets = sorted(base.glob("data/chunk-*/file-*.parquet"))
    columns = ["timestamp", "frame_index"] + [
        f"observation.state.hand_{side}_world{suffix}" for side in SIDES for suffix in ("", "_rotation")
    ]
    if not set(columns) <= set(pq.read_schema(parquets[0]).names):
        return None
    tables = [pq.read_table(path, columns=columns) for path in parquets]
    column = lambda name: np.concatenate([np.asarray(t[name].to_pylist(), dtype=np.float32) for t in tables])
    seconds = np.concatenate([t["timestamp"].to_numpy() for t in tables]).astype(np.float64)
    frame_index = np.concatenate([t["frame_index"].to_numpy() for t in tables])
    bad = {side: set() for side in SIDES}
    if (base / "bad_frame_ratio.json").is_file():
        for item in json.loads((base / "bad_frame_ratio.json").read_text()).get("hand_bad_frame_details", ()):
            for side in SIDES:
                if item.get(f"{side}_bad_reason") is not None:
                    bad[side].add(int(item["frame"]))
    return {
        side: (
            seconds,
            column(f"observation.state.hand_{side}_world"),
            column(f"observation.state.hand_{side}_world_rotation")[:, 0],
            np.isin(frame_index, list(bad[side])),
        )
        for side in SIDES
    }


def read_mcap(path: Path) -> dict | None:
    """Same arrays as read_lerobot, from the /pose/{side}_hand channels (seconds from the first pose)."""
    topics = {f"/pose/{side}_hand": side for side in SIDES}
    stamps, poses = {side: [] for side in SIDES}, {side: [] for side in SIDES}
    bad = {side: set() for side in SIDES}
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, _, message in reader.iter_decoded_messages(topics=[*topics, BAD_FRAME_TOPIC]):
            if channel.topic == BAD_FRAME_TOPIC:
                for problem in message.problem_type:  # "{side}:{reason}"
                    bad[problem.split(":")[0]].add(message.header.ts)
                continue
            side = topics[channel.topic]
            stamps[side].append(message.header.ts)
            # The 21 landmarks in the LeRobot order: world position and wxyz rotation.
            poses[side].append([[t.pos.x, t.pos.y, t.pos.z, t.quat.w, t.quat.x, t.quat.y, t.quat.z]
                                for t in message.transforms])
    if not any(stamps.values()):
        return None
    start = min(s[0] for s in stamps.values() if s)
    values = {}
    for side in SIDES:
        stamp = np.asarray(stamps[side], dtype=np.int64)
        pose = np.asarray(poses[side], dtype=np.float32).reshape(-1, 21, 7)
        values[side] = ((stamp - start) / 1.0e9, pose[..., :3], pose[:, 0, 3:], np.isin(stamp, list(bad[side])))
    return values


def nearest_ticks(seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """6 Hz ticks from time zero and the nearest source row for each tick."""
    if len(seconds) < 2 or not np.all(np.diff(seconds) > 0.0):
        raise ValueError("timestamps must be strictly increasing")
    tolerance = max(0.75 * float(np.median(np.diff(seconds))), 0.025)
    ticks = np.arange(int(np.floor(seconds[-1] * FPS + 1.0e-7)) + 1)
    targets = ticks / FPS
    right = np.clip(np.searchsorted(seconds, targets), 0, len(seconds) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(np.abs(seconds[left] - targets) <= np.abs(seconds[right] - targets), left, right)
    close = np.abs(seconds[nearest] - targets) <= tolerance
    return ticks[close], nearest[close]


def landmarks(sides: dict) -> dict[str, np.ndarray]:
    values = {}
    for side, (seconds, positions, wrist_quaternion, bad) in sides.items():
        ticks, nearest = nearest_ticks(seconds)
        positions, wrist_quaternion = positions[nearest], wrist_quaternion[nearest]
        valid = np.isfinite(positions).all(axis=(1, 2)) & np.isfinite(wrist_quaternion).all(axis=1)
        valid &= (np.linalg.norm(wrist_quaternion, axis=1) > 0.5) & ~bad[nearest]
        positions, wrist_quaternion = positions[valid], wrist_quaternion[valid]
        # Express every landmark in the wrist's own frame.
        inverse = Rotation.from_quat(np.repeat(wrist_quaternion[:, [1, 2, 3, 0]], 21, axis=0)).inv()
        local = inverse.apply((positions - positions[:, :1]).reshape(-1, 3)).reshape(-1, 21, 3)
        local[:, 0] = 0.0
        values[f"{side}_keypoints"] = local.astype(np.float32)
        values[f"{side}_ticks"] = ticks[valid]
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Directory with EgoSuite MCAP files or EgoDemo LeRobot episodes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    found = [(path, read_mcap) for path in args.input.rglob("*.mcap")]
    found += [(path, read_lerobot) for path in {p.parents[2] for p in args.input.rglob("data/chunk-*/file-*.parquet")}]
    for path, read in sorted(found):
        relative = path.relative_to(args.input)
        destination = args.output / relative.parent / f"{relative.name.removesuffix('.mcap')}.npz"
        if destination.is_file():
            continue
        sides = read(path)
        if sides is None:
            print(json.dumps({"episode": str(relative), "skipped": "no hand pose"}), flush=True)
            continue
        values = landmarks(sides)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **values)
        temporary.replace(destination)
        counts = {side: len(values[f"{side}_ticks"]) for side in SIDES}
        print(json.dumps({"episode": str(relative), "poses": counts}), flush=True)


if __name__ == "__main__":
    main()
