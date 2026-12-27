# Data sets, detectors and record format

## Data sets

| Data set | Classes | Images | Splits |
| --- | --- | --- | --- |
| DOTA-v1.0 ([Xia et al., 2018](https://arxiv.org/abs/1711.10398)) | 15 | 2,806 | calibration and evaluation on the validation set, cut into tiles of 1024 × 1024 pixels with an overlap of 200 pixels |
| DIOR-R (Cheng et al., 2022) | 20 | 23,463 | 11,725 for training and validation, 11,738 for testing |

## Source scenes

The data are split by source scene, that is, by original image. All tiles of a DOTA image belong to
the same part (`rotcert.splits.three_way_scene_split`); in DIOR-R, each image is one scene.

The scene identifier is the prefix of the tile name, for example `P0006` in
`P0006__1024__0___0.png`; `rotcert.splits.DEFAULT_SCENE_ID_REGEX` sets the pattern.
`rotcert.io.populate_scene_ids` fills missing identifiers from `image_id`, and
`rotcert.splits.assert_scene_level_splits` raises an error if there are none.

## Record format

The files are JSON Lines, defined in `rotcert/io.py`:

| Record | Fields |
| --- | --- |
| Detection | `image_id`, `scene_id`, `class`, `obb` as `[cx, cy, w, h, theta]` with theta in radians, `score` |
| Annotation | the fields of a detection without `score`, optional `gt_id` |
| Match (`rotcert match`) | `image_id`, `scene_id`, `class`, `pred_obb`, `gt_obb`, `pred_score`, `iou`, `match_type` (`tp`, `fp` or `fn`) |

## Detectors

- [RTMDet-R-l](https://arxiv.org/abs/2212.07784), mmrotate, Apache-2.0
- [Oriented R-CNN](https://arxiv.org/abs/2108.05699) with R-50-FPN, mmrotate, Apache-2.0

The DOTA detectors are published checkpoints; the DIOR-R detectors were trained on the DIOR-R training
and validation images. The package itself does not import mmrotate or PyTorch; only
`pipeline/score_rtmdet.py` does, with the mmrotate revision set by `--mmrotate-commit`.
