# Build your own Eigen basis

An Eigen basis is a PCA of robot-hand postures. To build one from human hand data:

1. Get MANO hand keypoints (from a MANO-fitted dataset, or from EgoSuite with the converter below).
2. Retarget them to your robot hand's joint angles.
3. Fit the PCA.

The output has the same format as the packaged bases in `src/action_bench/assets/`.

## Install

```bash
python -m pip install -e "./packages/eigendexplore" -e ".[retarget]"
```

Retargeting needs only the core dependencies. The `retarget` extra adds what the EgoSuite converter and the MANO helpers need: `pyarrow`, `mcap`, `mcap-protobuf-support`, `scipy`, `smplx` and `huggingface_hub` (for the `hf` command). `import action_bench` never imports any of this tooling.

Retargeting runs 4000 optimizer steps on each batch of up to 70,000 frames. Use a GPU for real datasets; on a GPU the objective is compiled with `torch.compile`. A CPU is fine for tens of thousands of frames and runs eagerly by default. Avoid `--compile` on a CPU: a compiled run pads every batch to 70,000 frames.

## Keypoint format

The retargeter takes one array of shape `(T, 21, 3)` per trajectory, in metres:

- **Order:** `action_bench.retargeting.MANO_KEYPOINT_NAMES`: wrist, then thumb, index, middle, ring and pinky, each from proximal to tip. These are the 16 MANO joints plus the fingertip vertices 744, 320, 443, 554 and 671.
- **Wrist-local:** the wrist is at the origin, and the axes are those of the MANO model frame, so the global wrist rotation is removed.
- **Canonical right:** to mirror a left hand into a right hand, negate x in the left MANO model frame. `mirror_left_to_right` does this. One right-hand basis serves both hands.
- **Time:** consecutive rows are neighbouring frames. If a trajectory has gaps, split it there. The packaged recipes were tuned at 6 Hz.

Store trajectories as `.npz` files with one array per trajectory. Array names can be anything.

### From MANO parameters

ARCTIC and GRAB provide MANO fits. For each frame, rebuild the keypoints with the global rotation set to zero:

```python
import numpy as np
import torch
from action_bench.retargeting.mano import canonical_keypoints, mano_layer

layer = mano_layer("path/to/mano", "left")  # directory with MANO_LEFT.pkl / MANO_RIGHT.pkl
keypoints = canonical_keypoints(layer, torch.as_tensor(hand_pose), torch.as_tensor(betas)[None], "left")
np.savez("keypoints/sequence01.npz", left=keypoints.numpy())
```

`hand_pose` is the `(T, 45)` axis-angle finger pose relative to the flat hand. Left hands come out already mirrored. The preprocessing in [ManipTrans](https://github.com/ManipTrans/ManipTrans/tree/a3d08cfe3c3a5868a7f057533bcaf759c5af4705) (commit `a3d08cf`) produces ARCTIC and GRAB keypoints in this convention.

Download the MANO model from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de). Its license does not allow redistribution, so it is not included here. The loader reads the official pickles without `chumpy`.

## EgoSuite

[EgoSuite-Open100K](https://huggingface.co/collections/LightwheelAI/egosuite-open100k) ([project page](https://egosuite100k.lightwheel.ai/)) is a gated egocentric dataset with tracked 3D hand landmarks, but no MANO parameters. Request access on each dataset card you need (review takes a few business days), then sign in with `hf auth login`.

| Part | Access request | Data |
|---|---|---|
| EgoStandard | [LightwheelAI/EgoStandard](https://huggingface.co/datasets/LightwheelAI/EgoStandard) | bucket `LightwheelAI/EgoStandard`: `EgoStandard/mcap/`, `EgoStandard-body/mcap/` |
| EgoPro | [LightwheelAI/EgoPro](https://huggingface.co/datasets/LightwheelAI/EgoPro) | bucket `LightwheelAI/EgoPro`: `EgoProStandard/mcap/`, `EgoProStandard-body/mcap/` |
| EgoDemo | [LightwheelAI/EgoDemo](https://huggingface.co/datasets/LightwheelAI/EgoDemo) | the dataset repository itself |

The full release is MCAP only, one file per episode at `{variant}/mcap/{task}/{episode}.mcap`. Each file bundles the videos with the pose, so the two buckets hold tens of terabytes. Any subset works, for example one task or one variant:

```bash
hf buckets sync "hf://buckets/LightwheelAI/EgoPro/EgoProStandard/mcap/Adjust Shelf Labels" \
  "data/egosuite/EgoProStandard/mcap/Adjust Shelf Labels"
```

EgoDemo is a 50-hour sample of the four pose variants (`EgoStand`, `EgoStand-body`, `EgoProStandard`, `EgoProStandard-body`), in both MCAP and LeRobot v3. The two formats hold the same episodes and give identical landmarks, so download one of them. LeRobot without the videos is the smallest:

```bash
hf download LightwheelAI/EgoDemo --repo-type dataset --local-dir data/egodemo \
  --include "*/lerobot/*/data/*" --include "*/lerobot/*/bad_frame_ratio.json"
# or the MCAP files: --include "*/mcap/*.mcap"
```

Two scripts turn either input into retargeter input:

```bash
python scripts/egosuite_landmarks.py --input data/egosuite --output work/egosuite/landmarks  # or data/egodemo
python scripts/egosuite_mano.py --landmarks work/egosuite/landmarks --output work/egosuite/keypoints \
  --mano-model path/to/mano
```

- `egosuite_landmarks.py` converts every episode below `--input`: each `.mcap` file and each LeRobot episode directory. From MCAP it decodes only the `/pose/left_hand`, `/pose/right_hand` and `/annotation/bad_frame/pose/hand` channels, not the video. For each episode it resamples both hands to 6 Hz, drops frames the dataset flags as bad, and expresses the landmarks in the wrist frame. Outputs mirror the input paths.
- `egosuite_mano.py` fits MANO to each episode and side. It fits a pose per frame and one hand shape per episode, and absorbs hand size into a per-frame scale. It then writes canonical-right keypoints with one array per side and contiguous segment. Fit errors are printed for each episode. A GPU is much faster.

Both scripts skip finished episodes, so an interrupted run resumes where it stopped.

## Retarget

```bash
python scripts/retarget.py --hand allegro --input work/egosuite/keypoints --output work/allegro/joints
```

Each output `.npz` mirrors its input path and holds the same array names. Each array has shape `(T, n_joints)` in radians, in the order of `load_hand_layout("allegro_right").joint_names`. The script prints landmark and fingertip errors as it goes.

Each packaged hand has a recipe in `src/action_bench/assets/{hand}/retarget.json`. A recipe contains:

- the hand's kinematic tree, extracted from the URDF named in its `urdf` block
- joint limits and the initial posture
- the robot links matched to points along each MANO finger
- the MANO-to-robot placement
- the objective and optimizer settings

The fit minimizes the weighted landmark distance plus a Huber penalty on joint changes between frames, using Adam projected onto the joint limits. To add another hand, write a recipe with the same structure and pass it with `--recipe`.

From Python:

```python
from action_bench.retargeting import Retargeter, packaged_recipe

results = Retargeter(packaged_recipe("sharpa"), device="cuda")([keypoints_a, keypoints_b])
results[0].joints  # (T, 22)
```

## Fit the basis

```bash
python scripts/fit_pca.py --hand allegro --input work/allegro/joints --output work/allegro/basis
```

This pools every frame of every input with equal weight. It applies no dataset weighting and makes no train/validation split. The PCA uses joint angles in radians, and the script stores all components. Coefficient bounds are the 1st and 99th percentiles. The script prints the rank that keeps 90% of the variance. To mix datasets in chosen proportions, resample them before fitting.

Use the basis in your own environment, as in the [README](../README.md#use-it-in-your-own-environment):

```python
from action_bench import load_eigendexplore

noise = load_eigendexplore("allegro", basis="work/allegro/basis")  # side="left" for a left hand
```

`k` defaults to the rank that keeps 90% of the variance; pass `k=` to override.

Actions are joint targets normalized to [-1, 1], in the layout's joint order.

## Data sources

- [ARCTIC](https://arctic.is.tue.mpg.de) and [GRAB](https://grab.is.tue.mpg.de): MANO-fitted hand–object interaction
- [ManipTrans](https://github.com/ManipTrans/ManipTrans/tree/a3d08cfe3c3a5868a7f057533bcaf759c5af4705) at `a3d08cfe3c3a5868a7f057533bcaf759c5af4705`: ARCTIC and GRAB preprocessing
- [EgoSuite-Open100K](https://huggingface.co/collections/LightwheelAI/egosuite-open100k): egocentric demonstrations with hand landmarks
- [MANO](https://mano.is.tue.mpg.de): hand model, downloaded separately
