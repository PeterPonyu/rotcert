# Analysis programs of the article

The programs cover:

- calibration by source scene and with pooled objects
- simulations with unequal numbers of objects per scene
- geometric trade-offs across nonconformity scores
- variation between training runs
- recall-risk planning and false-positive shares
- source grouping and image tiling
- synthetic image perturbations
- the comparison with EAV-DETR on CODrone
- the validation check with four detectors on DIOR-R

## Inputs

The programs read detections, annotations, the source grouping, role assignments, operating
thresholds and matching rules. `ROTCERT_ROOT` sets the data root, and the header of each program
describes the expected layout. The data sets are available from their providers; source-level records
are available from the corresponding author on request, subject to the terms of the providers.

The comparison with the EAV-DETR geometry code uses upstream commit
`fb99da7b0f49edffcd1fa9e45a4424e9ae86e1eb`. [TESTING.md](../TESTING.md) lists the commands and
external inputs of the tests.

## Definitions

- Source grouping keeps the tiles of one image together.
- Seeds vary the complete procedure, including role assignment and the choice of operating points.
- CODrone validation and test data share locations and recordings.
- Native EAV margin-score coverage and common-HCP coverage refer to different matched populations.
- Recall and false-positive shares are reported separately from the coverage of matched objects.

## Models

The [model collection](https://huggingface.co/PeterPonyu/rotcert-models) contains the four DIOR-R detectors and the EAV-DETR model for CODrone.
Its [manifest](https://huggingface.co/PeterPonyu/rotcert-models/blob/a6303b7ab4effbe6cdde6757bd350bb9e5a802d7/MANIFEST.json) lists data sets, seeds and configurations.
