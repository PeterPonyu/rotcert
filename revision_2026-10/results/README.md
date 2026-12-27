# Aggregate results of the article

The files contain the reported aggregate values with support counts, uncertainty intervals and
provenance; the file manifest lists their hashes. They cover:

- EAV-DETR on CODrone, complete validation and test exports (56,000 and 84,056 tiles)
- detection accuracy on the full test sets
- the validation check with four detectors on DIOR-R
- the values of the main and supplementary tables

## Definitions

- The class-macro recall of EAV is the mean of the TP/GT ratios of the classes.
- Native EAV margin-score coverage and common-HCP score events refer to different matched populations.
- Counts are object instances in overlapping tiles.
- CODrone validation and test data share 46 locations and 576 recordings.
- AP is computed from score-truncated exports.
- The outputs of the DIOR-R validation check were not used for selection; DIOR-R was also used during
  method development.

## Further data

The parameters of the evaluated models are in the [model collection](https://huggingface.co/PeterPonyu/rotcert-models), with file hashes in its
[manifest](https://huggingface.co/PeterPonyu/rotcert-models/blob/a6303b7ab4effbe6cdde6757bd350bb9e5a802d7/MANIFEST.json). Source-level records are available from the corresponding
author on request; please name the data set, detector, split, method and result file.
