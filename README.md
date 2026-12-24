# RotCert

RotCert computes conformal certificates for oriented object detection: for each class, a set of
rotated boxes that contains the true box with a stated probability, and a bound on the share of
missed objects. It accompanies the article:

> Zeyu Fu. *Angle-aware conformal certification for oriented object detection in
> optical aerial imagery*. Pattern Recognition 186 (2027) 115454.
> [doi:10.1016/j.patcog.2026.115454](https://doi.org/10.1016/j.patcog.2026.115454)

Project page with interactive illustrations: <https://peterponyu.github.io/rotcert/>

- Evaluated models: [Hugging Face collection](https://huggingface.co/PeterPonyu/rotcert-models)
- Version 0.3.0: [10.5281/zenodo.23184005](https://doi.org/10.5281/zenodo.23184005)
- Version 0.2.0: [10.5281/zenodo.22211671](https://doi.org/10.5281/zenodo.22211671)
- All versions: [10.5281/zenodo.21392292](https://doi.org/10.5281/zenodo.21392292)

## Installation and tests

```bash
python -m pip install -e '.[test]'
python -m pytest tests -q
```

The package uses NumPy, SciPy and Shapely and runs on a CPU. [TESTING.md](TESTING.md) lists the
tests of the analysis programs.

## Method

**Score.** Two rotated boxes are compared with the Gaussian Wasserstein distance. It is unchanged by
half a turn and independent of the rotation of a square.

**Location certificate.** The score is calibrated by source scene (hierarchical conformal
prediction). For independent and identically distributed scenes, the resulting set contains the true
box of a matched object, drawn uniformly within a new scene, with a probability of at least 1 − α on
average over the calibration data and the new scene. Objects of one scene may be dependent. The set
is reported as ranges of the centre and the heading.

**Recall certificate.** A confidence threshold is selected at which the mean share of missed objects
is at most β with confidence 1 − δ (Learn then Test). False alarms are reported separately.

## Usage

One list of scores per source scene gives the radius of the location certificate:

```python
from rotcert.scene import hcp_threshold
q = hcp_threshold([[0.2, 0.4], [0.3], [0.1, 0.5]], alpha=0.1)
# with too few scenes, the result is infinity
```

| Module | Content |
| --- | --- |
| `rotcert.gwd` | Gaussian Wasserstein score |
| `rotcert.scene` | calibration by source scene |
| `rotcert.geometry` | ranges of the centre and the heading |
| `rotcert.g2` | recall certificate |
| `rotcert.e2e` | joint certificate of detection and location |
| `rotcert.scores_ext` | further scores |

The command line calibrates with objects pooled by class. Recall outputs changed in version 0.3.0;
version 0.2.0 reproduces the earlier values.

## Results and data

- [revision_2026-10](revision_2026-10/README.md): analysis programs of the article and their inputs
- [revision_2026-10/results](revision_2026-10/results/README.md): aggregate results with file hashes
- [DATA_MANIFEST.md](DATA_MANIFEST.md): data sets, detectors and record format
- Dated folders: results of version 0.2.0
- [Model collection](https://huggingface.co/PeterPonyu/rotcert-models/tree/a6303b7ab4effbe6cdde6757bd350bb9e5a802d7): four detectors for DIOR-R and one for CODrone, with
  configurations and a [manifest](https://huggingface.co/PeterPonyu/rotcert-models/blob/a6303b7ab4effbe6cdde6757bd350bb9e5a802d7/MANIFEST.json)

The data sets are available from their providers. Source-level records are available from the
corresponding author on request, subject to the terms of the providers.

## Citation and licence

Please cite the article above; `CITATION.cff` contains the record. The software is available under
the MIT licence (`LICENSE`). [ZENODO.md](ZENODO.md) describes the archives.
