---
title: Pipeline
kicker: Reproduce
lede: The result records are on Zenodo. Splits are scene-level.
---

The public archive issues localization and recall certificates from sealed detector outputs. It does not retrain detectors.

**G1** fits a Mondrian Gaussian–Wasserstein ball (default α = 0.10). **G2** fits a Learn-then-Test recall bound at (β, δ) = (0.20, 0.05). Matching uses rotated IoU ≥ 0.5. Splits are **scene-level**; crop-level splitting is refused.

Result records for the ten G1 cells are archived at [Zenodo 10.5281/zenodo.23184005](https://doi.org/10.5281/zenodo.23184005). The repository test suite is the unit check; it does not retrain detectors.
